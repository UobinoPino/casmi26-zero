"""Several encoders read as one (casmi26.zero.ensemble).

Two encoders that differ in seed, in size and in the peaks they read of a query are put in the files of one run. The
mean of their scores must then come out of those files alone: from the tower of the checkpoint that holds both and
the merged predictions of the panel on the bench, from the queries encoded by both on Kaggle. Everything after the
encoder reads the whole as one encoder: the bench, Phase 1 and the inference run here on the two as on one, and Kaggle
gives every candidate the columns the bench measured. The quick measure the merge prints is the bench's own count,
before the bench is run.
"""
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")
torch = pytest.importorskip("torch")

import casmi26.zero
from casmi26.zero import bench, encdata, encoder, ensemble, infer, lanes, libev, rank, table
import test_zero_encoder
from test_zero_encoder import world
from test_zero_infer import query_file
from test_zero_rank import FEW

SIZE = {"base": 16, "s1": 12}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """The world, two small encoders (the first with its all copy too), the two as one run, and the bench on it."""
    tmp = tmp_path_factory.mktemp("ensemble")
    with pytest.MonkeyPatch.context() as patch:
        for name, parts in FEW.items():
            patch.setattr(test_zero_encoder, name, parts)
        w = world(tmp, n=700, extra=200, bronze=90)
    cache = tmp / "cache"
    encdata.build(w["data"], w["folds"], cache, coconut=w["coconut"], pubchem=w["pubchem"], bank_share=1.0)
    same = dict(d=32, layers=1, heads=2, ff=64, n_freq=8, fp_hidden=32, mol_hidden=32, k_known=12, k_bank=6, batch=16, warmup=5)
    cfgs = {"base": encoder.Config(emb=SIZE["base"], max_tokens=64, **same), "s1": encoder.Config(emb=SIZE["s1"], max_tokens=40, **same)}
    runs = {"base": tmp / "enc", "s1": tmp / "enc-s1"}
    for seed, name in enumerate(runs):
        encoder.train(cache, runs[name], "fold", minutes=0, steps=40, workers=0, seed=seed, cfg=cfgs[name], device="cpu", eval_minutes=1e9,
                      select=40, log_every=40)
    encoder.train(cache, runs["base"], "all", minutes=0, steps=30, workers=0, cfg=cfgs["base"], device="cpu", eval_minutes=1e9, log_every=30)
    encoder.pick(runs["base"])
    out = tmp / "enc-ens"
    res = ensemble.merge(list(runs.values()), out, list(runs), folds=w["folds"], coconut=w["coconut"], procs=2)
    report = lanes.run(w["folds"], out / "panel_pred_fold.npz", tmp / "bench", coconut=w["coconut"], pubchem=w["pubchem"],
                       ckpt=out / "enc_fold.pt", worlds=("B", "C", "D"), device="cpu")

    data = encoder.Data(cache)                                               # panel molecules, asked again as Enveda's platform asks
    panel = bench.load_panel(w["folds"])
    index = {m: i for i, m in enumerate(data.mols["mol"])}
    file_row = pd.read_parquet(cache / "rows.parquet", columns=["file_row"])["file_row"].to_numpy()
    enveda = np.isin(np.array(data.meta["libs"], dtype=object), libev.ENVEDA_LIBS)
    asked, rows, ids = [], [], []
    for m, role in zip(panel.frame["mol"], panel.frame["role"]):
        q = data.query_rows(index[m], cfgs["base"].max_spec)
        if role in ("gold", "silver") and len(q) and enveda[data.row_lib[q]].all() and len(asked) < 70:
            asked.append(m)
            rows += file_row[q].tolist()
            ids += [m] * len(q)
    extra = {"ms2_mzs": [500.0, 600.0], "ms2_normalized_intensities": [1.0, 0.5], "precursor_mz": 200.0, "adduct": "[M+H]+",
             "ionization_mode": "positive", "instrument_type": "timsTOF", "collision_energy_ev": [20.0], "molecule_id": "nothing_to_read"}
    test = query_file(tmp / "test.parquet", w["data"] / "train.parquet", np.array(rows), ids, [extra])
    return {"w": w, "tmp": tmp, "cache": cache, "cfgs": cfgs, "runs": runs, "out": out, "res": res, "report": report, "asked": asked,
            "test": test}


def test_the_files_of_two_encoders_give_the_mean_of_their_scores(pair):
    w, runs, out, tmp = pair["w"], pair["runs"], pair["out"], pair["tmp"]
    a, b = lanes.Tower(runs["base"] / "enc_fold.pt", "cpu"), lanes.Tower(runs["s1"] / "enc_fold.pt", "cpu")
    both = lanes.Tower(out / "enc_fold.pt", "cpu")
    assert (a.size, b.size, both.size) == (16, 12, 28) and len(both.members) == 2 and not a.members
    assert both.scale_fp == pytest.approx((a.scale_fp + b.scale_fp) / 2) and both.scale_emb == pytest.approx((a.scale_emb + b.scale_emb) / 2)
    assert both.step == max(a.step, b.step) == 40
    known = lanes.known_table(w["folds"], w["coconut"])
    fps = known["fp"]
    ea, eb, m = a(fps), b(fps), both(fps)
    share = a.scale_emb / (a.scale_emb + b.scale_emb)
    assert m.shape == (len(fps), 28) and np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)       # one embedding of unit length
    assert np.allclose(m[:, :16], np.sqrt(share) * ea, atol=1e-6) and np.allclose(m[:, 16:], np.sqrt(1 - share) * eb, atol=1e-6)

    pa, pb, pm = (dict(np.load(folder / "panel_pred_fold.npz")) for folder in (runs["base"], runs["s1"], out))
    assert pm["z"].dtype == pm["e"].dtype == np.float16 and pm["z"].shape == pa["z"].shape and pm["e"].shape == (len(pa["mol"]), 28)
    assert np.array_equal(pm["mol"], pa["mol"]) and np.array_equal(pm["mass"], pa["mass"]) and len(pm["mol"]) > 100
    assert np.allclose(np.linalg.norm(pm["e"].astype(np.float32), axis=1), 1, atol=2e-3)
    worst = apart = 0.0
    for j in range(0, len(pm["mol"]), 5):                                    # a query against every known structure
        s = lanes.window_scores(fps, m, pm["z"][j].astype(np.float32), pm["e"][j].astype(np.float32), both)
        sa = lanes.window_scores(fps, ea, pa["z"][j].astype(np.float32), pa["e"][j].astype(np.float32), a)["logit"]
        sb = lanes.window_scores(fps, eb, pb["z"][j].astype(np.float32), pb["e"][j].astype(np.float32), b)["logit"]
        assert set(s) == {"fp", "emb", "logit", "both"}
        worst = max(worst, float(np.abs(s["logit"] - (sa + sb) / 2).max()))
        apart = max(apart, float(np.abs(sa - sb).max()))
    assert worst < 0.02 < 0.5 < apart                                        # half precision, between encoders that do not say the same

    # one encoder alone is read as before, to the bit
    z, e = pa["z"].astype(np.float32), pa["e"].astype(np.float32)
    one = ensemble.combine([z], [e], [a.scale_fp], [a.scale_emb])
    assert one[0] is z and one[1] is e
    state = torch.load(runs["base"] / "enc_fold.pt", map_location="cpu", weights_only=False)
    assert ensemble.leaves(state) == [state] and ensemble.scales_of(state) == (a.scale_fp, a.scale_emb)
    whole = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    assert len(ensemble.leaves(whole)) == 2 and whole["names"] == ["base", "s1"] and whole["copy"] == "fold" and whole["seed"] == [0, 1]
    assert ensemble.leaves({"ensemble": [whole, state]}) == [*whole["ensemble"], state]

    # the members' predictions are matched by molecule; what cannot be one run is refused
    other = tmp / "shuffled"
    shutil.copytree(runs["s1"], other)
    order = np.random.default_rng(0).permutation(len(pb["mol"]))
    np.savez(other / "panel_pred_fold.npz", **{k: v[order] for k, v in pb.items()})
    again = ensemble.merge([runs["base"], other], tmp / "again", ["base", "s1"])
    got = np.load(tmp / "again" / "panel_pred_fold.npz")
    assert all(np.array_equal(got[k], pm[k]) for k in ("mol", "z", "e", "mass")) and "measure" not in again
    np.savez(other / "panel_pred_fold.npz", **{k: v[order[3:]] for k, v in pb.items()})
    with pytest.raises(ValueError, match="one split"):
        ensemble.merge([runs["base"], other], tmp / "bad", ["base", "s1"])
    with pytest.raises(ValueError, match="two runs"):
        ensemble.merge([runs["base"]], tmp / "bad")
    with pytest.raises(ValueError, match="one name per run"):
        ensemble.merge(list(runs.values()), tmp / "bad", ["s1", "s1"])
    with pytest.raises(ValueError, match="one of the runs"):
        ensemble.merge(list(runs.values()), runs["s1"])
    with pytest.raises(FileNotFoundError, match="fold copy"):
        ensemble.merge([runs["base"], tmp / "nothing"], tmp / "bad")
    with pytest.raises(ValueError, match="several encoders"):
        ensemble.merge([runs["base"], out], tmp / "bad")
    assert (runs["s1"] / "enc_fold.pt").stat().st_size == (other / "enc_fold.pt").stat().st_size   # nothing of a run was touched


def test_the_quick_measure_is_the_bench_and_the_bench_reads_the_whole_as_one_encoder(pair):
    w, runs, out, tmp, res = pair["w"], pair["runs"], pair["out"], pair["tmp"], pair["res"]
    assert res["ensemble"] == ["base", "s1"] and [m["all_copy"] for m in res["members"]] == [True, False]
    assert [m["emb"] for m in res["members"]] == [16, 12] and [m["seed"] for m in res["members"]] == [0, 1] and res["steps"] == 40
    ms = res["measure"]
    assert list(ms["places"]) == ["base", "s1", "together"] and ms["check"] < 0.02 and ms["in_window"] > 0.9   # two members: no "without"
    for by in ms["places"].values():
        assert by["every"]["n"] == ms["places"]["together"]["every"]["n"] > 100 and 0 < by["every"]["mrr25"] <= 1
        assert by["every"]["top1"] <= by["every"]["top5"] <= by["every"]["top25"]
    text = "\n".join(ensemble.lines(res))
    assert "against the best member" in text and "no all copy of s1" in text and "base its all copy" in text and "s1 its fold copy" in text

    report = pair["report"]                                                  # the bench on the files of the whole
    assert report["params"]["scales"]["emb"] == pytest.approx(res["scales"]["emb"]) and report["params"]["tower_step"] == 40
    assert report["scores"] == list(lanes.ORDERS) and report["order"] == "logit"
    reach = pd.read_csv(tmp / "bench" / "reach.csv").set_index("mol")
    places = pd.read_csv(out / "ensemble_places.csv").set_index("mol")
    assert len(places) == int(reach["predicted"].sum()) and places["in_window"].eq(reach.loc[places.index, "has2"]).all()
    assert np.array_equal(places["together"].to_numpy(), reach.loc[places.index, "rank_logit2"].to_numpy())    # the bench's own count
    alone = lanes.run(w["folds"], runs["base"] / "panel_pred_fold.npz", tmp / "bench-base", coconut=w["coconut"], ckpt=runs["base"] / "enc_fold.pt",
                      worlds=("B", "C", "D"), device="cpu")
    one = pd.read_csv(tmp / "bench-base" / "reach.csv").set_index("mol")
    assert np.array_equal(places["base"].to_numpy(), one.loc[places.index, "rank_logit2"].to_numpy()) and alone["order"] == "logit"
    rows = pd.read_parquet(tmp / "bench" / "lane_rows.parquet")
    assert set(rows["lane"]) == {2, 3} and np.isfinite(rows["s_emb"]).all() and rows["s_emb"].abs().max() <= 1 + 1e-3

    # three members: what the whole would be without each
    third = tmp / "enc-s2"
    shutil.copytree(runs["s1"], third)
    more = ensemble.merge([*runs.values(), third], tmp / "three", ["base", "s1", "s2"], folds=w["folds"], coconut=w["coconut"])
    names = list(more["measure"]["places"])
    assert names == ["base", "s1", "s2", "together", "without base", "without s1", "without s2"]
    p3 = pd.read_csv(tmp / "three" / "ensemble_places.csv")
    assert np.array_equal(p3["s1"], p3["s2"]) and np.array_equal(p3["without s1"], p3["without s2"])
    assert np.array_equal(p3["without base"], p3["s1"])                       # the mean of two copies of s1 is s1
    assert lanes.Tower(tmp / "three" / "enc_fold.pt", "cpu").size == 16 + 12 + 12 and "against all together" in "\n".join(ensemble.lines(more))


def test_kaggle_encodes_a_query_with_every_encoder_of_the_pack(pair):
    runs, out, tmp, cfgs, asked = pair["runs"], pair["out"], pair["tmp"], pair["cfgs"], pair["asked"]
    store = infer.Store(pair["test"])
    assert store.molecules == [*asked, "nothing_to_read"] and len(asked) > 30

    members, dev, note, ab = infer.load_encoders(out / "enc_fold.pt", "cpu")
    assert [c for _, c in members] == [cfgs["base"], cfgs["s1"]] and note["encoders"] == 2 and note["names"] == ["base", "s1"]
    assert note["copy"] == "fold" and note["copies"] == ["fold", "fold"] and note["step"] == 40 and note["seed"] == [0, 1]
    both = lanes.Tower(out / "enc_fold.pt", "cpu")
    assert np.mean(ab[0]) == pytest.approx(both.scale_fp) and np.mean(ab[1]) == pytest.approx(both.scale_emb)
    queries = [store.query_rows(i, cfgs["base"].max_spec) for i in range(len(store.molecules))]
    z, e, mass, todo = infer.encode_queries(store, queries, members, dev, ab, failed=None)
    assert todo.tolist() == list(range(len(asked))) and np.isnan(mass[-1]) and not z[-1].any() and e.shape == (len(asked) + 1, 28)
    pm = np.load(out / "panel_pred_fold.npz")
    at = {m: i for i, m in enumerate(pm["mol"].astype(str))}
    take = [at[m] for m in asked]
    assert np.abs(z[todo] - pm["z"][take].astype(np.float32)).max() < 0.02 and np.abs(e[todo] - pm["e"][take].astype(np.float32)).max() < 0.002
    assert np.array_equal(mass[todo], pm["mass"][take])
    assert np.array_equal(z, z.astype(np.float16).astype(np.float32)) and np.array_equal(e, e.astype(np.float16).astype(np.float32))

    # one encoder: the same function gives what the single functions give, to the bit, and needs nothing of the new module
    with pytest.MonkeyPatch.context() as patch:
        patch.delattr(casmi26.zero, "ensemble")
        patch.setitem(sys.modules, "casmi26.zero.ensemble", None)
        with pytest.raises(ImportError):
            from casmi26.zero import ensemble as _gone  # noqa: F401
        solo, dev1, note1, ab1 = infer.load_encoders(runs["s1"] / "enc_fold.pt", "cpu")
        z1, e1, mass1, todo1 = infer.encode_queries(store, queries, solo, dev1, ab1)
        alone = lanes.Tower(runs["s1"] / "enc_fold.pt", "cpu")
        with pytest.raises(ImportError):                                     # several encoders do need it
            infer.load_encoders(out / "enc_fold.pt", "cpu")
    assert len(solo) == 1 and "encoders" not in note1 and note1["copy"] == "fold" and note1["seed"] == 1
    assert ab1 == ([alone.scale_fp], [alone.scale_emb]) == tuple([x] for x in ensemble.scales_of(torch.load(runs["s1"] / "enc_fold.pt", weights_only=False)))
    model, cfg, _, _ = infer.load_encoder(runs["s1"] / "enc_fold.pt", "cpu")
    zz, ee, mm = infer.encode(model, cfg, dev1, [store.tokens(queries[i], cfg) for i in todo1])
    assert np.array_equal(z1[todo1], zz) and np.array_equal(e1[todo1], ee) and np.array_equal(mass1[todo1], mm) and e1.shape[1] == 12

    # a molecule whose query cannot be read costs that molecule only, whichever encoder fails on it
    real = infer.Store.tokens

    def broken(self, rows, cfg):
        if cfg.max_tokens == cfgs["s1"].max_tokens and len(rows) and rows[0] == queries[2][0]:
            raise RuntimeError("a spectrum the second encoder cannot read")
        return real(self, rows, cfg)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(infer.Store, "tokens", broken)
        failed: list = []
        z2, e2, mass2, todo2 = infer.encode_queries(store, queries, members, dev, ab, failed)
        assert [f[:2] for f in failed] == [(2, "query")] and 2 not in todo2 and len(todo2) == len(asked) - 1 and np.isnan(mass2[2])
        assert np.abs(z2[todo2] - z[todo2]).max() < 0.02 and not e2[2].any()  # other batches: the same numbers up to the padding
        with pytest.raises(RuntimeError, match="second encoder"):
            infer.encode_queries(store, queries, members, dev, ab, failed=None)

    # Kaggle's checkpoint: the copy that saw every molecule where there is one; a single-encoder loader refuses the whole
    kag = torch.load(out / "enc_all.pt", map_location="cpu", weights_only=False)
    assert kag["copies"] == ["all", "fold"] and kag["copy"] == "all+fold" and [s["step"] for s in kag["ensemble"]] == [30, 40]
    assert [m["kaggle"] for m in pair["res"]["members"]] == [{"copy": "all", "step": 30}, {"copy": "fold", "step": 40}]
    assert infer.load_encoders(out / "enc_all.pt", "cpu")[2]["copy"] == "all+fold"
    with pytest.raises(ValueError, match="load_encoders"):
        infer.load_encoder(out / "enc_all.pt", "cpu")
    wrong = dict(kag, ensemble=[kag["ensemble"][0], {**kag["ensemble"][1], "cfg": {**kag["ensemble"][1]["cfg"], "max_spec": 3}}])
    torch.save(wrong, tmp / "wrong.pt")
    with pytest.raises(ValueError, match="max_spec"):
        infer.load_encoders(tmp / "wrong.pt", "cpu")


def test_the_conditions_of_the_members_for_lane_5(pair):
    """casmi26.zero.lane5 condition_sets (--conds): the whole ensemble's bits, then those of groups of its members."""
    from casmi26.zero import lane5

    out, cfgs = pair["out"], pair["cfgs"]
    members, dev, _, ab = infer.load_encoders(out / "enc_fold.pt", "cpu")
    store = infer.Store(pair["test"])
    queries = [store.query_rows(i, cfgs["base"].max_spec) for i in range(len(store.molecules))]
    parts: list = []
    z, _e, _mass, todo = infer.encode_queries(store, queries, members, dev, ab, None, parts)
    assert len(parts) == 2 and all(p.shape == z.shape and not p[-1].any() for p in parts)
    sets = lane5.condition_sets(z, parts, ab, 3)
    assert len(sets) == 3 and sets[0] is z
    for one, group in zip(parts, sets[1:]):                          # two members, two groups: each group is one member
        assert np.array_equal(group, one.astype(np.float16).astype(np.float32))
    w = np.asarray(ab[0], np.float64) / np.sum(ab[0])                # ... and the whole is their weighted mean
    assert np.abs(z[todo] - (w[0] * parts[0] + w[1] * parts[1])[todo]).max() < 0.01
    assert lane5.condition_sets(z, parts, ab, 1) == [z] and lane5.condition_sets(z, None, ab, 1) == [z]
    with pytest.raises(ValueError, match="pack of several encoders"):
        lane5.condition_sets(z, parts[:1], ab, 3)
    with pytest.raises(ValueError, match="4 groups of members"):
        lane5.condition_sets(z, parts, ab, 5)


def test_kaggle_gives_every_candidate_what_the_bench_measured_with_two_encoders(pair):
    w, out, tmp, cache, asked = pair["w"], pair["out"], pair["tmp"], pair["cache"], pair["asked"]
    libev.run(cache, w["folds"], tmp / "bench", tmp / "rank", procs=2)
    ref = table.build(w["folds"], tmp / "bench", tmp / "rank", cache, tmp / "rank")
    rank.run(tmp / "rank", w["folds"], tmp / "bench", tmp / "rank", procs=2, rounds=30)
    pack = tmp / "pack"                                                      # what cluster/zero_pack.sh puts together
    pack.mkdir()
    shutil.copy(out / "enc_fold.pt", pack / "enc_all.pt")                    # the bench's own encoders: the outputs must be the bench's
    for name in ("rank_K.txt", "rank_P.txt", "rank.json"):
        shutil.copy(tmp / "rank" / name, pack / name)
    shutil.copy(tmp / "bench" / "bench.json", pack / "bench.json")
    shutil.copy(w["folds"] / "molecules.parquet", pack / "molecules.parquet")
    shutil.copy(w["coconut"], pack / "coconut.parquet")
    shutil.copytree(cache, pack / "lib")

    sub = tmp / "main" / "submission.csv"
    info = infer.run(pair["test"], pack, sub, pubchem=w["pubchem"], procs=2, errors="raise", device="cpu")
    assert info["fallbacks"] == [] and info["failed"] == [] and info["molecules"] == len(asked) + 1 and info["with_query"] == len(asked)
    assert info["encoder"]["encoders"] == 2 and info["encoder"]["names"] == ["base", "s1"] and info["K_by"] == "ranker"
    assert info["scales"]["emb"] == pytest.approx(pair["res"]["scales"]["emb"]) and info["scales"]["fp"] == pytest.approx(pair["res"]["scales"]["fp"])
    got = pd.read_parquet(sub.with_name("zinfer_candidates.parquet"))
    got["mol"] = got["molecule_id"]
    ref = ref[(ref["world"] == "B") & ref["mol"].isin(asked)]
    both = ref.merge(got, on=["mol", "set", "key14"], how="outer", suffixes=("", "_q"), indicator=True)
    assert (both["_merge"] == "both").all() and len(both) == len(ref) == len(got) > 100         # the same two sets, candidate by candidate
    assert set(both["set"]) == {"K", "P"} and (both["smiles"] == both["smiles_q"]).all()
    for c in ("g_n", "n_known", "n_pub", "q_nspec", "q_peaks", "q_tims", "q_mass"):
        assert np.array_equal(both[c].to_numpy(), both[f"{c}_q"].to_numpy()), c
    for c in ("fp", "emb", "logit", "fp_z", "emb_z", "fp_gap", "emb_gap", "logit_gap"):         # half precision of z and e: near, not equal
        assert np.allclose(both[c], both[f"{c}_q"], atol=0.03, rtol=0.01), c
    for c in ("fp_lr", "emb_lr", "logit_lr"):
        assert (np.abs(both[c] - both[f"{c}_q"]) < 1e-6).mean() > 0.97, c                       # a rank moves only between near ties
    lists = pd.read_csv(sub)
    assert lists["molecule_id"].tolist() == [*asked, "nothing_to_read"] and lists["smiles"].iloc[-1] == "C" and (lists["smiles"].iloc[:-1] != "C").all()
    said = infer.lines(info)
    assert said[0] == "ZINFER encoders: 2 read as one (base fold, s1 fold; steps up to 40)" and all(line.startswith("ZINFER") for line in said)
