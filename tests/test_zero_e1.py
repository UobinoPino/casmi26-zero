"""The encoder's recipe E1 on the small world of the encoder's tests: the hard decoys' table, natural products drawn more
often, the instrument hidden, the mass differences in the attention, the all copy that stops at the fold copy's choice.

What must hold: a hard decoy is a PubChem structure of the molecule's own window, never the molecule under another
drawing nor a tautomer of it, and the fold copy never draws one the split hides; every option is off unless asked for,
and a model built without them is the model it was; the attention's bias is the Fourier series of the mass difference
it says it is, and padding changes nothing.
"""
import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from casmi26.zero import encdata, encoder, hard, mine
from casmi26.zero import fp as zfp
from test_zero_encoder import world

CFG = dict(d=32, layers=2, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=48, max_spec=3, k_known=12, k_bank=6,
           batch=16, warmup=5)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e1")
    w = world(tmp, n=300, extra=900)                      # a PubChem large enough for windows with several structures
    cache = tmp / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    mine.run(w["folds"], w["pubchem"], tmp / "mine", coconut=w["coconut"], procs=1, near=3, soft=2, iso=3, known=2)
    info = hard.build(tmp / "mine", w["folds"], cache, tmp / "hard", procs=2)
    return {"w": w, "tmp": tmp, "cache": cache, "info": info}


def test_the_heavy_atom_graph_is_shared_by_tautomers_only():
    g = hard.graph
    assert g("OC1=NC=CC=C1") == g("O=C1NC=CC=C1") and g("CC(=O)CC") == g("CC(O)=CC")       # tautomers: one graph
    assert g("C[C@H](N)C(=O)O") == g("C[C@@H](N)C(=O)O")                                    # stereo is not in it
    assert g("CCO") != g("COC") and g("CCN") != g("CCO")                                    # isomers and other elements: another
    assert g("not a smiles") is None and g(None) is None
    assert hard.graphs(["CCO", "COC", "bad"] * 40, procs=2, chunk=30) == [g("CCO"), g("COC"), None] * 40


def test_the_hard_decoys_are_the_minings_pubchem_negatives_in_the_caches_order(made):
    tmp, info = made["tmp"], made["info"]
    neg = pd.read_parquet(tmp / "mine" / "neg.parquet")
    mols = pd.read_parquet(made["cache"] / "mols.parquet")
    fps, off = np.load(tmp / "hard" / "hard_fp.npy"), np.load(tmp / "hard" / "hard_off.npy")
    blocked, kind = np.load(tmp / "hard" / "hard_blocked.npy"), np.load(tmp / "hard" / "hard_kind.npy")
    assert fps.shape == (info["decoys"], zfp.NBYTES) and len(off) == len(mols) + 1 == info["molecules"] + 1 and off[-1] == len(fps)
    assert len(blocked) == len(kind) == len(fps) and set(kind) == {1, 2, 3} and info["decoys"] > 200
    pub = neg[neg["kind"].isin([1, 2, 3])]
    assert info["decoys"] + info["same_graph_dropped"] + info["unreadable"] == len(pub) and info["unreadable"] == 0
    st = pd.read_parquet(made["w"]["folds"] / "molecules.parquet")
    own_graphs = {m: {hard.graph(s) for s in g} for m, g in st.groupby("mol")["parent"]}
    by_mol = {m: g for m, g in pub.groupby("mol")}
    seen = 0
    for i, m in enumerate(mols["mol"]):
        mine_rows = by_mol.get(m)
        got = {r.tobytes() for r in fps[off[i] : off[i + 1]]}
        if mine_rows is None:
            assert not got
            continue
        kept = [s for s, same in zip(mine_rows["smiles"], mine_rows["same"]) if not (same and hard.graph(s) in own_graphs[m])]
        assert got == {zfp.packed(s).tobytes() for s in kept}                               # its own negatives, none with its graph
        assert zfp.packed(mols["parent"].iloc[i]).tobytes() not in got                      # never the molecule itself
        seen += len(got)
    assert seen == info["decoys"]
    assert int(blocked.sum()) == info["blocked"] == int(pub.merge(pd.DataFrame({"mol": mols["mol"]}), on="mol")["blocked"].sum()) - int(
        sum(b for m, g in by_mol.items() for s, same, b in zip(g["smiles"], g["same"], g["blocked"]) if same and hard.graph(s) in own_graphs[m]))
    again = hard.build(tmp / "mine", made["w"]["folds"], made["cache"], tmp / "hard", procs=1)   # kept while nothing changed
    assert again["seconds"] == info["seconds"] and again["decoys"] == info["decoys"]


def test_a_tautomer_of_the_molecule_is_never_a_decoy(tmp_path):
    cache, neg, folds = tmp_path / "cache", tmp_path / "mine", tmp_path / "folds"
    for d in (cache, neg, folds):
        d.mkdir()
    pd.DataFrame({"mol": ["m1", "m2"]}).to_parquet(cache / "mols.parquet", index=False)
    (cache / "meta.json").write_text(json.dumps({"signature": {"x": 1}}))
    pd.DataFrame({"mol": ["m1", "m2"], "parent": ["O=C1NC=CC=C1", "CCOC"], "smiles": ["O=C1NC=CC=C1", "CCOC"]}).to_parquet(folds / "molecules.parquet", index=False)
    rows = [("m1", 1, "OC1=NC=CC=C1", True, False),      # the tautomer: its graph and its formula
            ("m1", 1, "Oc1ccncc1", True, False),         # an isomer: kept
            ("m1", 3, "Nc1ccoc1", True, True),           # another isomer, hidden from a fold copy
            ("m2", 2, "CCCCO", True, False), ("m2", 2, "CC(C)OC", True, False),
            ("m2", 4, "CCCOC", True, False),             # a `known` negative: not this table's
            ("m3", 1, "CCO", False, False)]              # a molecule the cache does not hold
    pd.DataFrame(rows, columns=["mol", "kind", "smiles", "same", "blocked"]).assign(sim=0.5, key14="k").to_parquet(neg / "neg.parquet", index=False)
    info = hard.build(neg, folds, cache, tmp_path / "hard")
    assert info["decoys"] == 4 and info["same_graph_dropped"] == 1 and info["blocked"] == 1 and info["with_any"] == 2
    fps, off = np.load(tmp_path / "hard" / "hard_fp.npy"), np.load(tmp_path / "hard" / "hard_off.npy")
    assert off.tolist() == [0, 2, 4]
    assert {r.tobytes() for r in fps[:2]} == {zfp.packed("Oc1ccncc1").tobytes(), zfp.packed("Nc1ccoc1").tobytes()}
    assert np.load(tmp_path / "hard" / "hard_blocked.npy").tolist() == [False, True, False, False]


def test_the_options_change_what_the_stream_draws_and_the_fold_copy_keeps_its_promise(made):
    data = encoder.Data(made["cache"])
    plain = encoder.Config(**CFG)
    assert plain.k_hard == 0 and plain.np_weight == 1.0 and plain.hide_inst == 0.0 and plain.pair == 0
    base = next(iter(encoder.make_stream(data, plain, "fold", seed=0)))
    assert "negh" not in base and (base["ins"] >= 0).all()
    again = next(iter(encoder.make_stream(data, plain, "fold", seed=0)))                  # no option: the stream is what it was
    assert all((base[k] == again[k]).all() for k in base)

    cfg = encoder.Config(**CFG, k_hard=4, np_weight=5.0, hide_inst=0.5)
    with pytest.raises(ValueError, match="read_np"):
        encoder.make_stream(data, cfg, "fold", seed=0)
    data.read_np(made["w"]["folds"])
    with pytest.raises(ValueError, match="read_hard"):
        encoder.make_stream(data, cfg, "fold", seed=0)
    hidden_some = made["tmp"] / "hard_hidden"                # this world's PubChem hides nothing: a table that does
    if not hidden_some.exists():
        shutil.copytree(made["tmp"] / "hard", hidden_some)
        flags = np.load(hidden_some / "hard_blocked.npy")
        flags[::3] = True
        np.save(hidden_some / "hard_blocked.npy", flags)
    hard_fp = data.read_hard(hidden_some)
    assert hard_fp.shape[0] == data.hard_off[-1] == len(data.hard_blocked) and data.hard_blocked.any() and not data.hard_blocked.all()

    for copy in ("fold", "all"):
        stream = encoder.make_stream(data, cfg, copy, seed=1)
        rng = np.random.default_rng(0)
        drawn_blocked = 0
        for mol in stream.pool:
            h = stream.hard(int(mol), rng)
            got = h[h >= 0]
            assert len(h) == 4 and len(set(got)) == len(got)
            assert ((got >= data.hard_off[mol]) & (got < data.hard_off[mol + 1])).all()   # the molecule's own decoys, no other's
            drawn_blocked += int(data.hard_blocked[got].sum())
            free = int((~data.hard_blocked[data.hard_off[mol] : data.hard_off[mol + 1]]).sum()) if copy == "fold" else int(np.diff(data.hard_off)[mol])
            assert len(got) == min(4, free)
        assert (drawn_blocked == 0) if copy == "fold" else (drawn_blocked > 0)            # the fold copy never draws a hidden one

    stream = encoder.make_stream(data, cfg, "fold", seed=0)
    is_np = data.mol_np[stream.pool]
    assert 0.05 < is_np.mean() < 0.95
    st = pd.read_parquet(made["w"]["folds"] / "molecules.parquet")
    want = st.assign(np=st["in_coconut"] | (st["np_score"] > 0)).groupby("mol")["np"].any()
    assert (data.mol_np == data.mols["mol"].map(want).to_numpy(bool)).all()
    assert math.isclose(stream.p.sum(), 1.0) and math.isclose(stream.p[is_np][0] / stream.p[~is_np][0], 5.0)
    batches = [b for _, b in zip(range(24), iter(stream))]
    hidden = torch.cat([((b["ins"] == -1) & b["mask"]).any(1) for b in batches])
    whole = torch.cat([((b["ins"] == -1) | ~b["mask"]).all(1) for b in batches])
    assert (hidden == whole).all() and 0.35 < hidden.float().mean() < 0.65                # a whole query hides its instrument, or none of it
    answers = torch.cat([b["pos"] for b in batches]).numpy()
    drawn_np = data.mol_np[data.known_mol[answers]].mean()
    share = is_np.mean()
    assert abs(drawn_np - 5 * share / (5 * share + 1 - share)) < 0.08 and drawn_np > share + 0.1
    b = batches[0]
    assert b["negh"].shape == (16, 4) and (b["negh"] < len(hard_fp)).all()


def _batch(data, cfg, mols):
    queries = [data.tokens(data.query_rows(int(m), cfg.max_spec), cfg) for m in mols]
    return {k: torch.from_numpy(v) for k, v in encoder.collate(queries).items()}


def test_the_attention_reads_the_mass_difference_it_says_it_reads(made):
    data = encoder.Data(made["cache"])
    cfg = encoder.Config(**CFG, pair=1)
    torch.manual_seed(0)
    model = encoder.build_model(cfg)
    assert not hasattr(model, "body") and len(model.blocks) == 2
    assert all(float(b.w.abs().sum()) == 0 and float(b.v.abs().sum()) == 0 for b in model.blocks)   # it starts as a plain transformer
    assert {k for k in encoder.build_model(encoder.Config(**CFG)).state_dict() if "block" in k} == set()

    block = model.blocks[0]
    with torch.no_grad():
        block.w.normal_(); block.v.normal_()
    mass = torch.tensor([[120.0503, 102.0398, 77.0391, 0.0]], dtype=torch.float64)      # the last one is padding
    pad = torch.tensor([[False, False, False, True]])
    phase = mass.unsqueeze(-1) * model.freq
    bias = block.bias(phase.sin().float(), phase.cos().float(), pad)
    assert bias.shape == (1, 2, 4, 4) and torch.isinf(bias[..., 3]).all() and torch.isfinite(bias[..., :3]).all()
    delta = (mass[0, :3, None] - mass[0, None, :3]).unsqueeze(-1) * model.freq             # [3, 3, K], double
    for h in range(2):
        want = (delta.cos() * block.w[h].double()).sum(-1) + (delta.sin() * block.v[h].double()).sum(-1)
        assert torch.allclose(bias[0, h, :3, :3].double(), want, atol=2e-4)
    assert not torch.allclose(bias[0, 0, 0, 1], bias[0, 0, 1, 0])                           # which of the two is heavier counts

    # padding changes nothing, in evaluation as in training without dropout, and under mixed precision it still runs
    with torch.no_grad():
        for b in model.blocks:
            b.w.normal_(0, 0.5); b.v.normal_(0, 0.5)
    mols = np.flatnonzero((data.mol_known >= 0) & (np.diff(data.mol_off) > 0))[:6]
    together = _batch(data, cfg, mols)
    assert together["mask"].all(1).sum() < 6                                                # some queries are padded
    model.eval()
    with torch.no_grad():
        z, e, _ = encoder.run_model(model, together)
        for i, m in enumerate(mols):
            zi, ei, _ = encoder.run_model(model, _batch(data, cfg, [m]))
            assert torch.allclose(z[i], zi[0], atol=2e-4) and torch.allclose(e[i], ei[0], atol=2e-5)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            zb, eb, _ = encoder.run_model(model, together)
        assert torch.isfinite(zb).all() and torch.nn.functional.cosine_similarity(eb.float(), e).min() > 0.98
        zero = encoder.build_model(cfg)
        zero.load_state_dict(model.state_dict())
        for b in zero.blocks:
            b.w.zero_(); b.v.zero_()
        z0, _, _ = encoder.run_model(zero.eval(), together)
        assert not torch.allclose(z0, z, atol=1e-3)                                         # the bias reaches the output
    hidden = dict(together, ins=torch.full_like(together["ins"], -1))
    with torch.no_grad():
        zh, _, _ = encoder.run_model(model, hidden)
    assert torch.isfinite(zh).all() and not torch.allclose(zh, z, atol=1e-4)                # a hidden instrument is read as none


def test_the_mined_decoys_are_the_ones_this_model_ranks_highest(made):
    """--mine: the stream draws a pool of PubChem structures, the loss keeps the k_bank the model ranks highest, a
    near-twin of the answer is never kept, and none of it reaches the model: the checkpoint is what it would be anyway."""
    cache, tmp = made["cache"], made["tmp"]
    cfg = encoder.Config(**CFG)                                        # k_bank 6
    data = encoder.Data(cache)
    bank_fp = torch.from_numpy(np.load(cache / "bank_fp.npy"))
    known_fp = torch.from_numpy(np.load(cache / "known_fp.npy"))

    wide = encoder.make_stream(data, cfg, "fold", 0, bank=24)          # the pool is drawn, not the 6 of k_bank
    narrow = encoder.make_stream(data, cfg, "fold", 0)
    mols = [int(m) for m in wide.pool[:4]]
    assert len(wide.sample(mols[0], np.random.default_rng(0))["negb"]) == 24
    assert len(narrow.sample(mols[0], np.random.default_rng(0))["negb"]) == cfg.k_bank

    samples = [wide.sample(m, np.random.default_rng(m)) for m in mols]
    b = {k: torch.from_numpy(v) for k, v in encoder.collate(samples).items()}
    model = encoder.build_model(cfg)
    with torch.no_grad():
        z, e, _ = encoder.run_model(model, b)
    pool = b["negb"]
    kept, above = encoder.mine_bank(model, z, e, pool, known_fp[b["pos"]], bank_fp, cfg.k_bank)
    assert kept.shape == (len(mols), cfg.k_bank) and 0.0 <= float(above) <= 1.0
    for i in range(len(mols)):
        got = [int(x) for x in kept[i] if x >= 0]
        assert len(set(got)) == len(got)                               # every structure once
        assert set(got) <= {int(x) for x in pool[i] if x >= 0}          # out of that query's own pool

    # they are the best of the pool by the score the lists read, with the near-twins of the answer left out
    bits = zfp.unpack(bank_fp[pool[0].clamp(min=0)])
    ans = zfp.unpack(known_fp[b["pos"][0] : b["pos"][0] + 1])[0]
    with torch.no_grad():
        s_fp = bits @ z[0].float()
        s_emb = model.mol_embed(bits).float() @ e[0].float()
    inter = bits @ ans
    tani = inter / (bits.sum(-1) + ans.sum() - inter).clamp(min=1.0)
    ok = (pool[0] >= 0) & (tani <= 0.9)
    both = (s_fp / s_fp[ok].std() + s_emb / s_emb[ok].std()).masked_fill(~ok, float("-inf"))
    want = {int(pool[0][j]) for j in both.topk(min(cfg.k_bank, int(ok.sum()))).indices}
    assert {int(x) for x in kept[0] if x >= 0} == want

    tight, _ = encoder.mine_bank(model, z, e, pool, known_fp[b["pos"]], bank_fp, cfg.k_bank, max_sim=0.0)
    for i in range(len(mols)):                                          # with max_sim 0, only a disjoint fingerprint stays
        own = zfp.unpack(known_fp[b["pos"][i] : b["pos"][i] + 1])[0]
        for x in (int(v) for v in tight[i] if v >= 0):
            assert float((zfp.unpack(bank_fp[x : x + 1])[0] * own).sum()) == 0.0

    out = tmp / "mined"
    res = encoder.train(cache, out, "fold", minutes=0, steps=12, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9,
                        select=20, log_every=4, mine_pool=24, folds=made["w"]["folds"])
    assert res["mine"] == {"pool": 24, "keep": cfg.k_bank, "max_sim": 0.9, "from_step": cfg.warmup}
    assert res["cfg"] == encoder.asdict(cfg) and "mine" not in res["cfg"]        # not part of the model
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    encoder.build_model(encoder.Config(**state["cfg"])).load_state_dict(state["model"])
    assert res["steps"] == 12
    with pytest.raises(ValueError, match="more than --k-bank"):
        encoder.train(cache, out, "fold", minutes=0, steps=1, workers=0, cfg=cfg, device="cpu", mine_pool=cfg.k_bank)
    with pytest.raises(ValueError, match="Tanimoto"):
        encoder.train(cache, out, "fold", minutes=0, steps=1, workers=0, cfg=cfg, device="cpu", mine_pool=24, mine_sim=0.0)


def test_the_recipe_trains_both_copies_and_the_all_copy_stops_where_asked(made):
    cache, tmp = made["cache"], made["tmp"]
    cfg = encoder.Config(**CFG, k_hard=4, np_weight=3.0, hide_inst=0.15, pair=1)
    out = tmp / "out"
    with pytest.raises(ValueError, match="--hard"):
        encoder.train(cache, out, "fold", minutes=0, steps=5, workers=0, cfg=cfg, device="cpu", folds=made["w"]["folds"])
    with pytest.raises(ValueError, match="--folds"):
        encoder.train(cache, out, "fold", minutes=0, steps=5, workers=0, cfg=cfg, device="cpu", hard=tmp / "hard")
    res = encoder.train(cache, out, "fold", minutes=0, steps=40, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9, select=40, log_every=20,
                        hard=tmp / "hard", folds=made["w"]["folds"])
    assert res["steps"] == 40 and res["cfg"]["pair"] == 1 and res["cfg"]["k_hard"] == 4 and res["panel"]["every"]["n"] > 10
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    model = encoder.build_model(encoder.Config(**state["cfg"]))                             # as the bench and Kaggle build it
    model.load_state_dict(state["model"])
    assert any(float(b.w.abs().sum()) > 0 for b in model.blocks)                            # the series was learnt on
    data = encoder.Data(cache)
    z, e, _ = encoder.embed(model, data, np.arange(5), encoder.Config(**state["cfg"]), torch.device("cpu"), amp=False)
    assert np.isfinite(z).all() and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)

    every = encoder.train(cache, out, "all", minutes=0, steps=60, workers=2, cfg=cfg, device="cpu", eval_minutes=0.0, log_every=20,
                          hard=tmp / "hard", folds=made["w"]["folds"], until=3)
    assert every["steps"] == 3                                                              # stopped at step 3 itself
    assert encoder.pick(out).name == "enc_all_step0000003.pt" and (out / "enc_all.pt").exists()
    old = {k: v for k, v in state["cfg"].items() if k not in ("k_hard", "np_weight", "hide_inst", "pair")}
    assert encoder.Config(**old).pair == 0 and hasattr(encoder.build_model(encoder.Config(**old)), "body")   # a model saved before the options


def test_the_known_decoys_are_half_chosen_by_the_model_and_half_at_random(made):
    """--mine-known: a pool of known structures is drawn; of the k_known decoys the first `top` are the ones the model
    ranks highest (no near-twin of the answer), the others random ones of the rest of the pool, each structure once.
    With the hard decoys and the mined PubChem ones in the same run, and nothing of it in the checkpoint."""
    cache, tmp = made["cache"], made["tmp"]
    cfg = encoder.Config(**CFG)
    data = encoder.Data(cache)
    known_fp = torch.from_numpy(np.load(cache / "known_fp.npy"))
    wide = encoder.make_stream(data, cfg, "fold", 0, known=3 * cfg.k_known)
    mols = [int(m) for m in wide.pool[:4]]
    assert len(wide.sample(mols[0], np.random.default_rng(0))["neg"]) == 3 * cfg.k_known
    b = {k: torch.from_numpy(v) for k, v in encoder.collate([wide.sample(m, np.random.default_rng(m)) for m in mols]).items()}
    model = encoder.build_model(cfg)
    with torch.no_grad():
        z, e, _ = encoder.run_model(model, b)
    pool, top = b["neg"], cfg.k_known // 2
    kept, above = encoder.mine_bank(model, z, e, pool, known_fp[b["pos"]], known_fp, cfg.k_known, top=top)
    best, _ = encoder.mine_bank(model, z, e, pool, known_fp[b["pos"]], known_fp, top)
    assert kept.shape == (len(mols), cfg.k_known) and 0.0 <= float(above) <= 1.0
    assert torch.equal(kept[:, :top], best)                             # the chosen ones: the model's best, as for PubChem
    for i in range(len(mols)):
        got = [int(x) for x in kept[i] if x >= 0]
        assert len(set(got)) == len(got)                                # every structure once, chosen or random
        assert set(got) <= {int(x) for x in pool[i] if x >= 0}
        free = len({int(x) for x in pool[i] if x >= 0} - {int(x) for x in best[i] if x >= 0})
        assert int((kept[i, top:] >= 0).sum()) == min(cfg.k_known - top, free)
    again, _ = encoder.mine_bank(model, z, e, pool, known_fp[b["pos"]], known_fp, cfg.k_known, top=top)
    assert torch.equal(again[:, :top], kept[:, :top])                  # only the random half changes from draw to draw

    out = tmp / "mined-known"
    hcfg = encoder.Config(**CFG, k_hard=4)
    res = encoder.train(cache, out, "fold", minutes=0, steps=12, workers=0, cfg=hcfg, device="cpu", eval_minutes=1e9, select=20,
                        log_every=4, hard=tmp / "hard", folds=made["w"]["folds"], mine_pool=24, mine_known_pool=3 * cfg.k_known)
    assert res["steps"] == 12 and res["cfg"] == encoder.asdict(hcfg) and res["cfg"]["k_hard"] == 4
    assert res["mine_known"] == {"pool": 3 * cfg.k_known, "keep": cfg.k_known, "chosen": top, "max_sim": 0.9,
                                 "from_step": cfg.warmup}
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    encoder.build_model(encoder.Config(**state["cfg"])).load_state_dict(state["model"])
    with pytest.raises(ValueError, match="more than --k-known"):
        encoder.train(cache, out, "fold", minutes=0, steps=1, workers=0, cfg=cfg, device="cpu", mine_known_pool=cfg.k_known)
    with pytest.raises(ValueError, match="share"):
        encoder.train(cache, out, "fold", minutes=0, steps=1, workers=0, cfg=cfg, device="cpu", mine_known_pool=24, mine_known_share=0.0)
