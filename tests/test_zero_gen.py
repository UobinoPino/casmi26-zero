"""The generators of lane 5 (casmi26.zero.gen): symbols, the data without the panel, the noise, the two ways of writing."""

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from casmi26.zero import fp as zfp  # noqa: E402
from casmi26.zero import gen  # noqa: E402

TRAIN = ["CCO", "CCCCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CC", "OCC1OC(O)C(O)C(O)C1O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
         "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCCCCCCC(=O)O", "COc1ccc(C=O)cc1O", "NCCc1ccc(O)c(O)c1", "CC(=O)Nc1ccc(O)cc1",
         "OC(=O)c1ccccc1O", "CCOC(=O)c1ccccc1", "c1ccc2[nH]ccc2c1", "CC1=CC(=O)CC(C)(C)C1", "O=C(O)CCc1ccccc1", "COc1ccccc1OC"]
HIDDEN = ["CC(C)(C)c1ccc(O)cc1", "O=C(O)C=Cc1ccc(O)cc1"]


def _key(smiles):
    from rdkit import Chem

    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("gen")
    folds = root / "folds"
    folds.mkdir()
    rows = [{"inchikey14": _key(s), "smiles": s, "canon": s, "parent": s, "trainable": True} for s in TRAIN]
    rows += [{"inchikey14": _key(s), "smiles": s, "canon": s, "parent": s, "trainable": False} for s in HIDDEN]
    pd.DataFrame(rows).to_parquet(folds / "molecules.parquet", index=False)
    # COCONUT lists a hidden structure under its key, another drawn with stereo and without a key that matches, a salt,
    # a charged structure, a labelled one and a structure of another element
    coco = pd.DataFrame({"smiles": [HIDDEN[0], "O=C(O)/C=C/c1ccc(O)cc1", "CC(=O)[O-].[Na+]", "C[N+](C)(C)C", "[2H]C(=O)O", "CC[Si](C)(C)C",
                                    "C[C@H](N)C(=O)OCCCC", "CCCCCCCC(=O)O", "OCC(O)COCCCC"],
                         "key14": [_key(HIDDEN[0]), "XXXXXXXXXXXXXX", "A", "B", "C", "D", "E", "F", "G"]})
    coco.to_parquet(root / "coconut.parquet", index=False)
    info = gen.build_data(folds, root / "data", coconut=root / "coconut.parquet", procs=1, with_np=False, min_count=1, held=2)
    return root, info


def test_symbols_and_clean():
    for s in ("CC(=O)Oc1ccccc1C(=O)O", "C[N+](=O)[O-]", "Clc1ccc(Br)cc1", "C1CC1C%10CCCCC%10"):
        assert "".join(gen.tokenize(s)) == s
    assert gen.tokenize("C?C") is None
    v = gen.Vocab(sorted(set(gen.tokenize("CC(=O)Oc1ccccc1"))))
    ids = v.encode("CC(=O)O")
    assert v.decode([gen.BOS] + ids + [gen.EOS, gen.PAD]) == "CC(=O)O" and v.encode("CCN") is None
    assert gen.clean("CC(=O)[O-].[Na+]") is None and gen.clean("C[N+](C)(C)CCCCCC") is None and gen.clean("[2H]C(=O)CCCCCO") is None
    mol, smiles, mass = gen.clean("C[C@H](N)C(=O)OCCCC")
    assert "@" not in smiles and abs(mass - 145.1103) < 1e-3
    assert gen.clean("CCO") is None and gen.clean("CCO", 0, 1e9) is not None     # under the mass range
    assert gen.clean("CCCC[N+](=O)[O-]") is not None                             # a nitro group is neutral as a whole


def test_data_hides_the_panel(data):
    root, info = data
    df = pd.read_parquet(root / "data" / "mols.parquet")
    hidden = {gen.clean(s)[1] for s in HIDDEN}
    assert not hidden & set(df["smiles"]) and info["hidden_left"] == 0
    assert info["hidden_by_key"][1] == 1 and info["hidden_by_fingerprint"] == 1      # one by its key, its twin by its fingerprint
    assert gen.clean("C[C@H](N)C(=O)OCCCC")[1] in set(df["smiles"]) and gen.clean("OCC(O)COCCCC")[1] in set(df["smiles"])
    kept = [s for s in TRAIN if gen.clean(s)]
    assert 12 <= len(kept) < len(TRAIN) and df["smiles"].is_unique and (df["src"] == 0).sum() == len(kept) and (df["src"] == 1).sum() == 2
    assert int(df["held"].sum()) == 1
    assert not df["smiles"].str.contains(r"\.|\+|Si|@|2H").any()
    t = gen.Table(root / "data")
    assert [t.smiles(i) for i in range(len(t))] == df["smiles"].tolist() and len(t.vocab) == info["symbols"] + 3
    assert 16 <= gen.canvas_length(200.0, t.canvas) <= gen.MAX_LEN


def test_noise_tables():
    rng = np.random.default_rng(0)
    truth = rng.random((400, zfp.NBITS)) < 0.02
    prob = np.where(truth, rng.beta(5, 2, truth.shape), rng.beta(1, 60, truth.shape))
    noise = gen.fit_noise(truth, prob)
    assert noise["n"] == 400 and np.allclose(noise["on_cum"][..., -1], 1) and np.allclose(noise["off"].sum(-1), 1)
    on = np.flatnonzero(truth[0])
    kept = []
    for _ in range(200):
        bits, buckets = gen.corrupt(on, noise, rng)
        assert len(bits) == len(set(bits.tolist())) <= gen.MAX_BITS and buckets.min() >= 1 and buckets.max() <= gen.TOP
        assert (np.diff(buckets) <= 0).all()
        kept.append(np.isin(on, bits).mean())
    shown = float((prob[truth] >= gen.TAU).mean())
    assert abs(np.mean(kept) - shown) < 0.05                           # true bits are shown as often as the encoder shows them
    z = np.full(zfp.NBITS, -8.0)
    z[[5, 9, 77]] = [3.0, 0.0, -1.0]
    bits, buckets = gen.condition_from_logits(z)
    assert bits.tolist() == [5, 9, 77] and buckets.tolist() == [9, 5, 2]
    c = gen.pack_conditions([(bits, buckets), gen.condition_from_bits(np.array([1]))], [100.0, 200.0])
    assert c["bits"].shape == (2, 3) and c["bits"][1].tolist() == [1, zfp.NBITS, zfp.NBITS]
    assert "default" in gen.noise_report(gen.default_noise()) and "panel molecules" in gen.noise_report(noise)


def _tiny(kind, vocab):
    torch.manual_seed(0)
    return gen.Config(kind=kind, dim=48, layers=2, heads=4, ff=96, cond_layers=1, dropout=0.0, batch=8, vocab=vocab)


def test_one_symbol_at_a_time_is_the_whole_forward(data):
    """The cache of the beam search gives the logits of the whole causal forward."""
    t = gen.Table(data[0] / "data")
    cfg = _tiny("g", len(t.vocab))
    model = gen.build_model(cfg).eval()
    ids = t.vocab.encode(t.smiles(3))
    x = torch.tensor([[gen.BOS] + ids])
    c = {k: torch.from_numpy(v) for k, v in gen.pack_conditions([gen.condition_from_bits(np.array([3, 40, 900]))], [180.0]).items()}
    with torch.no_grad():
        mem, mask = model.memory(c["bits"], c["buckets"], c["mass"])
        whole = model(x, mem, mask)
        cache = [{} for _ in model.blocks]
        steps = [model(x[:, i : i + 1], mem, mask, cache=cache, offset=i)[:, 0] for i in range(x.shape[1])]
    assert torch.allclose(whole[0], torch.stack(steps, 1)[0], atol=1e-4)
    # padding the condition changes nothing
    c2 = {k: torch.from_numpy(v) for k, v in gen.pack_conditions([gen.condition_from_bits(np.array([3, 40, 900])),
                                                                 gen.condition_from_bits(np.arange(9))], [180.0, 50.0]).items()}
    with torch.no_grad():
        mem2, mask2 = model.memory(c2["bits"], c2["buckets"], c2["mass"])
        assert torch.allclose(model(x, mem2[:1], mask2[:1]), whole, atol=1e-4)


def test_finish_adds_up_the_writings():
    mass = 46.04186                                                   # ethanol
    df, st = gen.finish([("CCO", math.log(0.2)), ("OCC", math.log(0.3)), ("COC", math.log(0.4)), ("CCCO", math.log(0.9)), ("C(C", 0.0),
                         ("", 0.0)], mass)
    assert df["smiles"].tolist() == ["CCO", "COC"] and abs(math.exp(df["score"].iloc[0]) - 0.5) < 1e-9
    assert st["writings"] == 6 and abs(st["valid"] - 4 / 6) < 1e-9 and abs(st["right_mass"] - 3 / 6) < 1e-9
    df, _ = gen.finish([("CCO", None), ("OCC", None), ("COC", None)], mass)
    assert df["smiles"].tolist() == ["CCO", "COC"] and abs(math.exp(df["score"].iloc[0]) - 2) < 1e-9


@pytest.mark.parametrize("kind", ["g", "f"])
def test_a_generator_learns_its_structures(data, tmp_path, kind):
    """A small model trained on the fixture's structures writes one back from its true bits; the files of a run."""
    root, _ = data
    res = gen.train(root / "data", tmp_path / kind, kind=kind, steps=900, workers=0, device="cpu",
                    overrides={"dim": 64, "layers": 2, "heads": 4, "ff": 128, "cond_layers": 1, "batch": 16, "lr": 2e-3, "dropout": 0.0,
                               "uncond": 0.05}, name=f"{kind}t")
    assert res["steps"] == 900 and (tmp_path / kind / "gen.pt").exists() and (tmp_path / kind / "gen.json").exists()
    model, vocab, cfg, state = gen.load(tmp_path / kind / "gen.pt", torch.device("cpu"))
    assert cfg.kind == kind and state["name"] == f"{kind}t" and len(vocab) == cfg.vocab
    t = gen.Table(root / "data")
    from rdkit import Chem

    hits = held = 0
    g = torch.Generator().manual_seed(0)
    picks = [i for i in range(len(t)) if not t.held[i]][:8]
    for i in picks:
        on = np.flatnonzero(zfp._generator().GetFingerprintAsNumPy(Chem.MolFromSmiles(t.smiles(i))))
        df, st = gen.generate(model, vocab, kind, gen.condition_from_bits(on), float(t.mass[i]), state["canvas"], torch.device("cpu"),
                              width=8, samples=16, steps=24, generator=g)
        hits += bool(len(df)) and df["smiles"].iloc[0] == t.smiles(i)
        assert st["writings"] > 0
        if kind == "g":                                                     # held to the mass: what it writes has it
            dh, sh = gen.generate(model, vocab, kind, gen.condition_from_bits(on), float(t.mass[i]), state["canvas"], torch.device("cpu"),
                                  width=8, hold=True)
            held += bool(len(dh)) and dh["smiles"].iloc[0] == t.smiles(i)
            assert sh["right_mass"] == sh["valid"] and sh["right_mass"] >= st["right_mass"], (sh, st)
    assert hits >= (6 if kind == "g" else 4), hits
    assert kind != "g" or held >= hits, (held, hits)


def test_a_cut_training_goes_on(data, tmp_path):
    """A run that was cut goes on from its saved weights: the steps and the minutes before count as done."""
    root, _ = data
    small = {"dim": 32, "layers": 1, "heads": 2, "ff": 64, "cond_layers": 1, "batch": 8, "lr": 1e-3}
    out = tmp_path / "g"
    first = gen.train(root / "data", out, kind="g", steps=120, workers=0, device="cpu", overrides=small, name="gt")
    state = torch.load(out / "gen.pt", weights_only=False)
    assert first["resumed_at_step"] == 0 and state["step"] == 120 and state["seen"] == first["structures_seen"] and state["seconds"] > 0
    again = gen.train(root / "data", out, kind="g", steps=200, workers=0, device="cpu", overrides=small, name="gt", resume=True)
    assert again["resumed_at_step"] == 120 and again["steps"] == 200 and again["structures_seen"] > first["structures_seen"]
    assert again["curve"][-1]["loss"] < first["curve"][0]["loss"]                 # it did not start again from nothing
    # without --resume the same folder starts from the first step
    assert gen.train(root / "data", out, kind="g", steps=30, workers=0, device="cpu", overrides=small)["resumed_at_step"] == 0
    # another model in the folder is refused
    with pytest.raises(SystemExit):
        gen.train(root / "data", out, kind="f", steps=40, workers=0, device="cpu", overrides=small, resume=True)
    # weights saved before the minutes were kept (the first night's): their minutes are measured from the pace
    state = torch.load(out / "gen.pt", weights_only=False)
    state["step"] = 400
    for k in ("seconds", "seen"):
        state.pop(k)
    torch.save(state, out / "gen.pt")
    import time

    start = time.time()
    res = gen.train(root / "data", out, kind="g", minutes=0.2, workers=0, device="cpu", overrides=small, resume=True)
    took = time.time() - start
    assert res["resumed_at_step"] == 400 and res["steps"] - 400 >= gen.PACE[1] and abs(res["minutes"] - 0.2) < 0.03
    assert took < 0.2 * 60 - 0.5                                                  # the steps before were counted as minutes done
    assert torch.load(out / "gen.pt", weights_only=False)["seconds"] >= 0.2 * 60 - 1


def test_the_margin_test_can_take_a_few_gold():
    import inspect

    assert inspect.signature(gen.margin_test).parameters["n_gold"].default == 0


def test_the_probe_s_pieces():
    """A quarter of the encoder can be asked for by name, and the places of a condition are counted against the truth."""
    rng = np.random.default_rng(1)
    truth = rng.random((300, zfp.NBITS)) < 0.02
    prob = np.where(truth, rng.beta(5, 2, truth.shape), rng.beta(1, 60, truth.shape))
    bad = rng.random(300) < 0.5                                       # half of the molecules: the encoder knows nothing
    prob[bad] = rng.beta(1, 8, (int(bad.sum()), zfp.NBITS))
    noise = gen.fit_noise(truth, prob)
    on = np.flatnonzero(truth[0])
    best = [gen._places_of(gen.corrupt(on, noise, rng, 0), on) for _ in range(40)]
    worst = [gen._places_of(gen.corrupt(on, noise, rng, gen.QUALITY - 1), on) for _ in range(40)]
    assert np.mean([b["recall"] for b in best]) > np.mean([w["recall"] for w in worst]) + 0.2
    assert np.mean([b["precision"] for b in best]) > np.mean([w["precision"] for w in worst])
    got = gen._places_of((np.array([1, 2, 3, 4]), np.array([9, 8, 3, 1])), np.array([2, 4, 50]))
    assert got == {"filled": 4, "true": 2, "recall": 2 / 3, "precision": 0.5, "sure": 2, "sure_true": 1}
    assert "probe" in gen.probe_report({"name": "g", "kind": "g", "molecules": 0, "true_bits": 0.0, "shown": 0.0, "places": {}, "loss": {},
                                        "written": {}, "minutes": 0.0})[0]


def test_the_tuning_s_pieces(data):
    """The panel molecules a tuning trains on and holds, and the loss of the right answer with the encoder's bits."""
    import inspect
    import types

    import torch

    vocab = gen.Table(data[0] / "data").vocab
    smiles = ["CCO", "CCN", "c1ccccc1O", "not a molecule", "CC(=O)O"]
    frame = pd.DataFrame({"mol": [f"m{i}" for i in range(5)], "smiles": smiles, "readable": [True, True, True, False, True],
                          "fold": [0, 1, 0, 1, 2], "mass": [46.04, 45.06, 94.04, 0.0, 60.02]})
    panel = types.SimpleNamespace(frame=frame)
    rng = np.random.default_rng(0)
    z = {"mol": np.array(["m0", "m1", "m2", "m3"]), "z": rng.normal(-3, 2, (4, zfp.NBITS)).astype(np.float16),
         "mass": np.array([46.0, np.nan, 94.0, 1.0], np.float32)}
    fold = frame["fold"].to_numpy()
    items = gen._panel_items(panel, z, vocab, lambda i: fold[i] != 0)
    held = gen._panel_items(panel, z, vocab, lambda i: fold[i] == 0)
    assert [it["i"] for it in items] == [1]                 # m3 cannot be read, m4 has no prediction
    assert [it["i"] for it in held] == [0, 2]
    assert items[0]["mass"] == pytest.approx(45.06)         # no query mass: the structure's
    assert held[0]["mass"] == pytest.approx(46.0)
    assert all(it["ids"] == vocab.encode(it["smiles"]) for it in items + held)
    cfg = _tiny("g", len(vocab))
    model = gen.build_model(cfg)
    loss = gen._answer_loss(model, held, cfg, torch.device("cpu"))
    assert math.isfinite(loss) and loss > 0
    assert math.isnan(gen._answer_loss(model, [], cfg, torch.device("cpu")))
    assert inspect.signature(gen.margin_test).parameters["fold"].default is None
    res = {"name": "g1", "holdout": 2, "trained_on": 2700, "batch": 128, "real": 64, "steps": 3000, "minutes": 31.0, "held": 680,
           "curve": [{"step": 1, "real": 0.8, "simulated": 0.25}, {"step": 3000, "real": 0.4, "simulated": 0.26}],
           "held_loss": {"before": 0.77, "after": 0.6, "along": [{"step": 500, "loss": 0.7}]},
           "before": {"encoder/gold": {"n": 38, "in1": 0.0, "in10": 0.0, "in25": 0.0, "in100": 0.02, "mrr25": 0.0, "right_mass": 0.04}},
           "after": {"encoder/gold": {"n": 38, "in1": 0.05, "in10": 0.1, "in25": 0.1, "in100": 0.2, "mrr25": 0.07, "right_mass": 0.3}}}
    lines = gen.tune_report(res)
    assert len(lines) == 3 and "0.77 before -> 0.60 after; along the way 0.70 at 500" in lines[1]
    assert "in 100 2.0% -> 20.0%" in lines[2] and "gold (38)" in lines[2]
    res["before"] = {}
    res["after"]["encoder/gold"]["structures"] = 41.0
    lines = gen.tune_report(res)
    assert len(lines) == 3 and "by the tuned weights, gold (38): in 100 20.0%" in lines[2] and "->" not in lines[2]
    assert inspect.signature(gen.tune).parameters["with_before"].default is True


def test_what_the_writings_add_to_a_list():
    """The answer's reciprocal rank in a list that takes the generator's first n writings from place k on."""
    p = np.array([0, 1, 3, 25, 0, 2])          # the answer's place in the list (0: not there)
    g = np.array([1, 0, 2, 0, 4, 0])           # among the writings
    wrote = np.array([5, 5, 5, 5, 5, 0])       # (the last molecule: no writing)
    got = gen.merged_rr(p, g, wrote, k=2, n=3)
    # 0: writing 1 at place 2 | 1: the list's first stays | 2: the list's third moves to 6, writing 2 stands at 3
    # 3: place 25 moves out, no writing | 4: writing 4 is not among the first 3 | 5: nothing came in, the list's second stays
    assert np.allclose(got, [1 / 2, 1.0, 1 / 3, 0.0, 0.0, 1 / 2])
    assert np.allclose(gen.merged_rr(p, g, wrote, k=1, n=5), [1.0, 1 / 6, 1 / 2, 0.0, 1 / 4, 1 / 2])
    assert np.allclose(gen.merged_rr(p, np.zeros(6, int), np.zeros(6, int), k=1, n=20), [0, 1, 1 / 3, 1 / 25, 0, 1 / 2])


def test_a_second_phase_on_the_encoder_s_own_conditions(data, tmp_path):
    """A generator goes on from another run's weights, and most of its examples are training molecules with the bits an
    encoder that never saw them gave (held_cond.npz of the encoder's cross-fit)."""
    root, _ = data
    t = gen.Table(root / "data")
    mols = pd.read_parquet(root / "folds" / "molecules.parquet")
    mols["mol"] = mols["inchikey14"]
    folds = tmp_path / "folds"
    folds.mkdir()
    mols.to_parquet(folds / "molecules.parquet", index=False)
    names = mols["mol"].tolist()
    rng = np.random.default_rng(0)
    n, draws = len(names), 2
    bits = np.full((n, draws, gen.MAX_BITS), -1, np.int16)
    buckets = np.zeros((n, draws, gen.MAX_BITS), np.uint8)
    for j in range(n):
        for d in range(draws):
            k = int(rng.integers(3, 30))
            bits[j, d, :k], buckets[j, d, :k] = rng.choice(zfp.NBITS, k, replace=False), rng.integers(1, 10, k)
    mass = np.repeat(mols["smiles"].map(lambda x: gen.clean(x, 0.0, 1e9)[2]).to_numpy(float)[:, None], draws, 1)
    half = n // 2
    for k, sl in enumerate((slice(0, half), slice(half, n))):
        np.savez_compressed(tmp_path / f"held_cond_{k}.npz", mol=np.array(names[sl]), bits=bits[sl], buckets=buckets[sl], mass=mass[sl], part=k, parts=2, step=1)
    files = [tmp_path / "held_cond_0.npz", tmp_path / "held_cond_1.npz"]
    real = gen.load_real(files, folds, t.vocab)
    trainable = set(mols.loc[mols["trainable"], "mol"])
    assert real["asked"] == n and 0 < len(real["ids"]) == len(trainable) == real["bits"].shape[0] and real["bits"].shape[1:] == (draws, gen.MAX_BITS)
    cfg = _tiny("g", len(t.vocab))
    cfg.random_smiles, cfg.uncond = 0.9, 0.0
    stream = gen.make_stream(t, gen.default_noise(), cfg, 0, real, 1.0)        # every example is one of them
    conds = {(tuple(b[b >= 0].tolist()), round(float(m), 3)) for bb, mm in zip(real["bits"], real["mass"]) for b, m in zip(bb, mm)}
    batch = next(iter(stream))
    for row, m in zip(batch["bits"].numpy(), batch["mass"].numpy()):
        shown = tuple(int(x) for x in row if x < zfp.NBITS)
        assert any(shown == c and abs(float(m) - cm) < 0.01 for c, cm in conds)
    kw = dict(workers=0, device="cpu", overrides={"dim": 48, "layers": 2, "heads": 4, "ff": 96, "cond_layers": 1, "batch": 8})
    first = gen.train(root / "data", tmp_path / "one", "g", steps=20, **kw)
    res = gen.train(root / "data", tmp_path / "two", "g", steps=50, workers=0, device="cpu", overrides={"batch": 8}, folds=folds,
                    init=tmp_path / "one" / "gen.pt", real=files, real_share=0.75)
    assert first["steps"] == 20 and res["steps"] == 50 and res["resumed_at_step"] == 20 and res["real"] == {"molecules": len(trainable), "share": 0.75}
    state = torch.load(tmp_path / "two" / "gen.pt", weights_only=False)
    assert state["cfg"]["dim"] == 48 and state["step"] == 50                                    # the first run's network
    with pytest.raises(SystemExit, match="need the split"):
        gen.train(root / "data", tmp_path / "no", "g", steps=2, real=files, **kw)
    with pytest.raises(SystemExit, match="cannot start"):
        gen.train(root / "data", tmp_path / "no", "f", steps=2, init=tmp_path / "one" / "gen.pt", **kw)


def test_the_held_beam_reads_a_smiles_as_rdkit_does():
    """casmi26.zero.massbeam gives a whole SMILES RDKit's mass: its hydrogens, aromatic or in brackets, rings, charges."""
    from casmi26.zero import massbeam as mb

    smiles = TRAIN + HIDDEN + ["C[N+](C)(C)CC(=O)[O-]", "O=S(=O)(O)c1ccccc1", "CCOP(=O)(O)O", "FC(F)(F)c1ccccc1", "Clc1ccc(Br)cc1I",
                               "C1CC2CCC1C2", "O=[N+]([O-])c1ccccc1", "c1ccsc1", "c1ccoc1", "CS(C)=O", "CP(C)C", "O=c1cc[nH]cc1",
                               "C%10CC%10", "CC#N", "C=CC=O"]
    for s in smiles:
        c = gen.clean(s, 0.0, 1e9)
        assert c is not None, s
        assert abs(mb.formula_mass(c[1], gen.tokenize) - c[2]) < 1e-6, s
    for s in ("C(", "CC1", "C=", "C)", "1CC"):                              # open, or not a structure at all
        assert mb.formula_mass(s, gen.tokenize) is None, s
    for tok, kind in (("[13CH3]", mb.NEVER), ("[Si]", mb.NEVER), ("[nH]", mb.ATOM), (".", mb.NEVER), ("%12", mb.RING), ("Br", mb.ATOM)):
        assert mb.read_token(tok)[0] == kind, tok


def test_a_held_beam_ends_only_at_the_query_s_mass(data):
    """Even a model that was never trained ends, held, only structures of the query's mass; free, it does not. (A trained
    one finds its structures held as well as free: test_a_generator_learns_its_structures.)"""
    t = gen.Table(data[0] / "data")
    cfg = _tiny("g", len(t.vocab))
    model = gen.build_model(cfg).eval()
    cond = gen.condition_from_bits(np.array([3, 40, 900]))
    ethanol = gen.clean("CCO", 0.0, 1e9)[2]
    for mass in [ethanol] + np.sort(t.mass)[:3].tolist():
        df, st = gen.generate(model, t.vocab, "g", cond, float(mass), None, torch.device("cpu"), width=16, hold=True)
        assert st["right_mass"] == st["valid"], st                             # what it ends has the mass (or nothing)
        for smi in df["smiles"]:
            assert abs(gen.clean(smi, 0.0, 1e9)[2] - mass) <= gen.PPM * 1e-6 * mass
    _, free = gen.generate(model, t.vocab, "g", cond, ethanol, None, torch.device("cpu"), width=16)
    assert free["right_mass"] < 0.5
