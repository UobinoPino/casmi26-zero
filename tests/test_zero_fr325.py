"""FR 3-25 (casmi26.zero.fr325): places 1 and 2 never move, the others go by -place + 3 x z as in the public notebook;
the files are found and loaded only with their pinned hashes; through after.apply the step runs last. The public files
are not here: a stand-in with the same interface (fragfeat's functions, model.FRNet) plays them, pinned by its own hashes."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from casmi26.zero import after, fr325  # noqa: E402
from test_zero_after import ADDUCTS, N_TEST, Store, a_list  # noqa: E402

FRAGFEAT = '''import numpy as np
HAVE_NUMBA = True
def warmup():
    return True
def merge_spectra(spectra):
    return {"mz": np.concatenate([s["mz"] for s in spectra]), "it": np.concatenate([s["it"] for s in spectra])}
def query_table(spec):
    return None
def featurize(spec, qtab, smiles):
    if smiles == "bad":
        raise ValueError("cannot read it")
    return dict(node_cat=np.zeros(2, np.int64), node_x=np.zeros((2, 3), np.float32), edge=np.array([[0, 1]]), edge_cat=np.zeros(1, np.int64),
                edge_x=np.zeros((1, 2), np.float32), peak_x=np.zeros((1, 7), np.float32), glob_x=np.array([float(len(smiles))], np.float32))
'''
MODEL = '''import torch
class FRNet(torch.nn.Module):
    def __init__(self, d=128, layers=5, no_frag=False):
        super().__init__()
        self.a = torch.nn.Parameter(torch.ones(1))
    def forward(self, b):
        return b["glob_x"][:, 0] * self.a
'''


@pytest.fixture()
def assets(tmp_path, monkeypatch):
    d = tmp_path / "input" / "someone" / fr325.SLUG
    d.mkdir(parents=True)
    (d / "fragfeat.py").write_text(FRAGFEAT)
    (d / "model.py").write_text(MODEL)
    torch.save({"args": {"d": 4}, "state": {"a": torch.ones(1)}, "ep": 1}, d / "fr_model.pt")
    monkeypatch.setattr(fr325, "PINS", {n: fr325.sha(d / n) for n in ("fragfeat.py", "model.py")})
    monkeypatch.setattr(fr325, "MODELS", (("fr_model.pt", fr325.sha(d / "fr_model.pt")),))
    test = tmp_path / "test.parquet"
    pd.DataFrame({"molecule_id": ["m1", "m2", "m1"], "ms2_mzs": [[50.0, 60.0], [70.0, 80.0], [90.0, 95.0]],
                  "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.2], [0.3, 0.1]], "adduct": ["[M+H]+", "[M-H]-", "[M+H]+"],
                  "ionization_mode": ["positive", "negative", "positive"], "precursor_mz": [200.0, 180.0, 200.0]}).to_parquet(test)
    return d, test


def test_the_order_keeps_the_first_two():
    assert fr325.order(6, [0.0] * 6) == list(range(6))                             # no difference: nothing moves
    assert fr325.order(3, [0, 0, 9]) == [0, 1, 2]                                  # three or fewer: nothing to order
    assert fr325.order(6, [np.nan] * 6) == list(range(6))
    new = fr325.order(6, [9.0, 9.0, 0.0, 0.0, 0.0, 9.0])
    assert new[:2] == [0, 1] and new[2] == 5                                       # the last one, liked, comes third
    assert fr325.order(6, [0, 0, 1, 1, 1, 1]) == list(range(6))                    # a tie in z: the place decides
    small = fr325.order(6, [0.0, 0.0, 0.0, 0.0, 0.01, 0.02], w=0.0)
    assert small == list(range(6))                                                 # weight 0: the place alone
    z = fr325.zscore([1.0, np.nan, 3.0])
    assert np.isnan(z[1]) and z[0] == pytest.approx(-1.0) and z[2] == pytest.approx(1.0)
    assert np.allclose(fr325.ensemble([[1.0, 2.0]]), [1.0, 2.0])


def test_the_files_are_found_by_their_hashes(assets, tmp_path):
    d, _ = assets
    assert fr325.find(tmp_path / "input") == d
    (d / "model.py").write_text(MODEL + "\n# changed\n")
    assert fr325.find(tmp_path / "input") is None


def test_the_lists_are_ordered_again(assets):
    d, test = assets
    sc = fr325.Scorer(d, test)
    assert set(sc.spectra) == {"m1", "m2"} and len(sc.spectra["m1"]) == 2 and sc.spectra["m2"][0]["mode"] == -1
    lists = {0: a_list([("C", 0.5), ("N", 0.2), ("O", 0.1), ("bad", 0.05), ("CCCCCCCC", 0.04), ("S", 0.03)]),
             1: a_list([("C", 0.5), ("N", 0.2), ("O", 0.1), ("CCCCCCCC", 0.04)]),       # m2: two peaks, too few
             2: a_list([("C", 0.5), ("N", 0.2)])}
    out, info = fr325.rerank(lists, ["m1", "m2", "m3"], sc)
    assert out[0]["smiles"].tolist() == ["C", "N", "CCCCCCCC", "bad", "O", "S"]   # no score: z 0, above the ones it beats
    assert out[1]["smiles"].tolist() == lists[1]["smiles"].tolist() and out[2] is lists[2]
    assert info["scored"] == 1 and info["changed"] == 1 and info["third_changed"] == 1 and info["few_peaks"] == 1 and info["short"] == 1
    assert info["feature_errors"] == 1
    _, info = fr325.rerank(lists, ["m1", "m2", "m3"], sc, budget_s=-1.0)
    assert info["over_budget"] == 3 and info["scored"] == 0


def test_fr325_runs_last_through_apply(assets, tmp_path):
    d, test = assets
    store = Store([(0, 0, 200.0, [50.0, 60.0, 70.0], [1.0, 0.5, 0.2])])
    store.molecules = ["m1"]
    lists = {0: a_list([("C", 0.5), ("N", 0.2), ("O", 0.1), ("CCCCCCCC", 0.04)])}
    out, info = after.apply("fr325", lists, store, tmp_path, ADDUCTS, N_TEST, fr=d, test=test)
    assert out[0]["smiles"].tolist() == ["C", "N", "CCCCCCCC", "O"] and info["lists_changed"] == 1 and info["firsts_changed"] == 0
    assert any(x.startswith("ZINFER after fr325: 1 of 1 lists scored") for x in after.lines(info))
    out, info = after.apply("fr325", lists, store, tmp_path, ADDUCTS, N_TEST, fr=tmp_path / "nowhere", test=test, on_error=lambda s, e: None)
    assert info["failed_steps"] == ["fr325"] and out[0]["smiles"].tolist() == ["C", "N", "O", "CCCCCCCC"]
