"""casmi26.zero.tune: the nested search of the rankers' settings, and the fast board its trials are read on."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from casmi26.zero import bench, rank, tune


def _table(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """A small evidence table: every molecule has a list in worlds B, C and D; the known structures hold the answer in
    B, PubChem in C, the derivatives in D for half of the molecules. The column `fp` tells the answer, noisily."""
    rng = np.random.default_rng(seed)
    rows, gid = [], 0
    for m in range(n):
        role = ("gold", "silver", "bronze")[m % 3]
        for world in ("B", "C", "D"):
            for kind, lane, size in (("K", 2, 6), ("P", 3, 5), ("D", 4, 7)):
                right = {"B": "K", "C": "P", "D": "D"}[world] == kind and (world != "D" or m % 2 == 0)
                for j in range(size):
                    y = int(right and j == 0)
                    key = f"ANS{m}" if y else f"{kind}{m}{world}{j}"
                    if kind == "P" and j == 4:                            # a structure the known ones list too: it counts once
                        key = f"K{m}{world}3"
                    if kind == "K" and world == "C" and j == 5 and m % 10 == 0:
                        key, y = f"ANS{m}", 1                             # an answer that slipped into a lane that may not know it
                    rows.append({"mol": f"m{m}", "world": world, "set": kind, "lane": lane, "key14": key, "smiles": "C" * (1 + len(rows) % 9),
                                 "y": y, "gid": gid, "fold": m % 5, "role": role, "fp": 1.2 * y + rng.normal(), "emb": rng.normal()})
                gid += 1
    return pd.DataFrame(rows)


def _parts(t: pd.DataFrame, rng) -> dict:
    return {k: (rank.Sets(t, k), rng.normal(size=int((t["set"] == k).sum())), temp) for k, temp in (("K", 1.0), ("P", 1.3), ("D", 0.8))}


PRIORS = {"K": 0.5, "P": 0.2, "D": 0.1}


def _plain(parts: dict, top: int = bench.TOP) -> dict:
    """{(mol, world): 1 / place of the answer} the slow way: the gate's rows, the bench's dropping, one line per structure."""
    rows = rank.gated(list(parts.values()), PRIORS)
    out = {}
    for (m, w), g in rows.groupby(["mol", "world"], sort=False):
        ans = f"ANS{m[1:]}"
        g = g[~((g["key14"] == ans) & ~g["lane"].map(lambda ln: ln in bench.ANSWER_FROM[w]))]
        g = g.sort_values("final", ascending=False, kind="stable").drop_duplicates("key14")
        place = np.flatnonzero(g["key14"].to_numpy() == ans)
        out[(m, w)] = 1.0 / (place[0] + 1) if len(place) and place[0] < top else 0.0
    return out


def test_the_fast_board_is_the_list():
    t = _table()
    parts = _parts(t, np.random.default_rng(1))
    board = tune.Board(parts, PRIORS)
    assert board.n == 180 and board.worlds == ["B", "C", "D"]
    want = _plain(parts)
    got = board.rr()
    assert np.allclose(got, [want[(m, w)] for m, w in zip(board.mol, board.world)])
    assert int(board.drop.sum()) == 6 and 0 < (got > 0).mean() < 1
    # the first places only
    short = tune.Board(parts, PRIORS, top=2)
    want2 = _plain(parts, top=2)
    assert np.allclose(short.rr(), [want2[(m, w)] for m, w in zip(short.mol, short.world)]) and (short.rr() > 0).sum() < (got > 0).sum()
    # one set's scores replaced: the list made of the new scores, and today's list is still there afterwards
    new = np.random.default_rng(2).normal(size=len(parts["K"][0].t))
    want3 = _plain({**parts, "K": (parts["K"][0], new, 0.7)})
    got3 = board.rr({"K": board.logp_of("K", new, 0.7)})
    assert np.allclose(got3, [want3[(m, w)] for m, w in zip(board.mol, board.world)]) and np.allclose(board.rr(), got)
    # only the folds asked for are read
    some = board.rr(folds=[0, 3])
    inside = np.isin(board.fold, [0, 3])
    assert np.allclose(some[inside], got[inside]) and not some[~inside].any()
    # the value: each world its share, each molecule its role's weight
    by_hand = sum(bench.QUOTA[w] * (board.rw * got)[board.world == w].sum() / board.rw[board.world == w].sum() for w in ("B", "C", "D"))
    assert abs(board.value(got) - by_hand) < 1e-12
    assert abs(board.value(got, [0]) - sum(bench.QUOTA[w] * (board.rw * got)[(board.world == w) & (board.fold == 0)].sum()
                                           / board.rw[(board.world == w) & (board.fold == 0)].sum() for w in ("B", "C", "D"))) < 1e-12
    # a molecule that cannot live in a world is left out of it
    lives = tune.Board(parts, PRIORS, {"C": {f"m{m}" for m in range(30)}})
    assert int((lives.counts & (lives.world == "C")).sum()) == 30 and int((lives.counts & (lives.world == "B")).sum()) == 60
    sums = board.sums(got)
    assert set(sums) == {"B", "C", "D"} and abs(sum(sums["B"].values()) - got[board.world == "B"].sum()) < 1e-9
    # a set with no prior is not in the list
    none = tune.Board(parts, {**PRIORS, "D": 0.0})
    assert not none.rr()[none.world == "D"].any()


def test_the_temperature_is_the_rankers_own():
    t = _table(120, seed=7)
    for kind, scale in (("K", 0.3), ("K", 1.0), ("K", 4.0), ("P", 2.0), ("D", 0.05), ("D", 30.0)):
        sets = rank.Sets(t, kind)
        s = scale * (sets.t["fp"].to_numpy() + 0.3 * np.random.default_rng(1).normal(size=len(sets.t)))
        rows = sets.rows(sets.use)
        temp, loss = tune.temperature(s[rows], *sets.targets(sets.use))
        assert temp == rank.temperature(s[rows], *sets.targets(sets.use))
        assert loss == rank.nll(s[rows] / temp, *sets.targets(sets.use))


def test_who_proposes_the_trials():
    s = tune.Sampler(0, "random")
    asked = s.ask(40)
    assert asked[0][1] == tune.today() and s.name == "random draws"
    for _, p in asked[1:]:
        assert set(p) == set(tune.SPACE)
        for name, (lo, hi, how) in tune.SPACE.items():
            assert lo <= p[name] <= hi and (how != "logint" or isinstance(p[name], int))
    s.tell(None, 1.0, 0.5)                                              # nothing to learn from: no error either
    assert len({p["num_leaves"] for _, p in asked}) > 5
    assert "rate 0.05" in tune.brief(tune.today()) and "leaves 15" in tune.brief(tune.today())


def test_the_trials_of_optuna():
    pytest.importorskip("optuna")
    s = tune.Sampler(0, "optuna", startup=3)
    assert s.name.startswith("optuna")
    first = s.ask(3)
    assert first[0][1] == tune.today()
    for j, (h, p) in enumerate(first):
        assert set(p) == set(tune.SPACE) and isinstance(p["num_leaves"], int)
        s.tell(h, 1.0 + j, 0.5 - 0.1 * j) if j < 2 else s.tell(h)       # the third was stopped early
    more = s.ask(4)
    for h, p in more:
        assert all(lo <= p[name] <= hi for name, (lo, hi, _) in tune.SPACE.items())
        s.tell(h, float("nan"), 0.1)                                    # a trial without a number is a trial lost
    assert len(s.study.trials) == 7 and sum(t.values is not None for t in s.study.trials) == 2


@pytest.fixture()
def small():
    t = _table(90, seed=3)
    parts = _parts(t, np.random.default_rng(4))
    sets = parts["K"][0]
    tune._W.clear()
    tune._W.update(sets=sets, x=sets.t[["fp", "emb"]].to_numpy(np.float32), features=["fp", "emb"], threads=1, cap=60)
    yield sets, tune.Board(parts, PRIORS)
    tune._W.clear()


def test_a_search_and_the_fold_it_never_saw(small, monkeypatch):
    sets, board = small
    study = tune.search("K", sets, board, None, 0, [0, 1, 2, 3, 4], tune.Sampler(0, "random"), trials=6, seconds=1e9, batch=3)
    # (a set this small has no leaf of 200 rows: the trials that ask for one are lost, and the search goes on)
    assert len(study["trials"]) + study["stopped"] + len(study["failed"]) == 6 and len(study["trials"]) >= 3
    base = study["today"]
    assert base["id"] == 0 and base["params"] == tune.today() and set(base["rounds"]) == {1, 2, 3, 4}     # the outer fold is never read
    assert study["loss"]["loss"] <= base["loss"] and study["mrr"]["mrr"] >= base["mrr"]
    assert all(1 <= t["rounds_fit"] <= 60 and np.isfinite(t["loss_half"]) for t in study["trials"])
    # the column that tells the answer is found: the set's answers stand higher than today's random scores put them
    assert base["mrr"] > board.value(board.rr(folds=[1, 2, 3, 4]), [1, 2, 3, 4])
    got = tune.outer_scores(None, study, 0, seeds=2)
    rows = int(sets.rows(sets.fold == 0).sum())
    assert set(got) == {"today", "loss", "mrr"} and all(v.shape == (2, rows) and np.isfinite(v).all() for v in got.values())
    if study["loss"]["id"] == study["mrr"]["id"]:
        assert np.array_equal(got["loss"], got["mrr"])
    s = np.zeros(len(sets.t), np.float32)
    s[sets.rows(sets.fold == 0)] = got["today"][0]
    loss, mrr, temp = tune.measure(sets, board, "K", s, [0])
    assert np.isfinite(loss) and 0 <= mrr <= 1 and temp > 0
    plain = tune._plain(study)
    assert "handle" not in plain["today"] and len(plain["trials"]) == len(study["trials"])
    import json

    json.dumps(plain)                                                   # a search is written as it is

    # the search on every fold: no fold is left out
    whole = tune.search("K", sets, board, None, None, [0, 1, 2, 3, 4], tune.Sampler(1, "random"), trials=2, seconds=1e9, batch=2)
    assert set(whole["today"]["rounds"]) == {0, 1, 2, 3, 4}

    # trials worse than half of the finished ones on both numbers stop at half of their folds; today's never does
    monkeypatch.setattr(tune, "PRUNE_AFTER", 2)
    pruned = tune.search("K", sets, board, None, 0, [0, 1, 2, 3, 4], tune.Sampler(5, "random"), trials=12, seconds=1e9, batch=2)
    assert len(pruned["trials"]) + pruned["stopped"] + len(pruned["failed"]) == 12 and pruned["stopped"] >= 1 and pruned["today"]["id"] == 0

    # the time is the limit when it is short: one batch, never none
    quick = tune.search("K", sets, board, None, 0, [0, 1, 2, 3, 4], tune.Sampler(0, "random"), trials=50, seconds=0.0, batch=2)
    assert len(quick["trials"]) + quick["stopped"] + len(quick["failed"]) == 2


def test_settings_the_trees_refuse_are_a_trial_lost(small, monkeypatch):
    sets, board = small
    fit = rank.fit

    def picky(*a, **k):
        params = a[9] if len(a) > 9 else k.get("params")
        if params and params != tune.today():
            raise ValueError("no such settings")
        return fit(*a, **k)

    monkeypatch.setattr(rank, "fit", picky)
    study = tune.search("K", sets, board, None, 0, [0, 1, 2, 3, 4], tune.Sampler(0, "random"), trials=4, seconds=1e9, batch=2)
    assert len(study["trials"]) == 1 and len(study["failed"]) == 3 and "no such settings" in study["failed"][0]["error"]
    assert study["loss"]["id"] == study["mrr"]["id"] == 0
