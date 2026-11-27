"""cluster/ms2mol_fp.py (m5): the fingerprint bridge, beam search through it, corruption, the merged rankings."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
_dir = Path(__file__).resolve().parents[1] / "cluster"
sys.path.insert(0, str(_dir))
spec = importlib.util.spec_from_file_location("ms2mol_fp", _dir / "ms2mol_fp.py")
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
mm = fp.mm


def _model(nb=128):
    v = mm.Vocab(mm.tokenize("CC(=O)Oc1ccccc1C(=O)O") + mm.tokenize("N1CCOCC1"))
    return v, fp.FP2Mol(len(v.itos), d=32, bridge_layers=1, dec_layers=1, heads=4, ff=64, fp_bits=nb, chunks=16,
                        max_len=40).eval()


def test_chunks_fold_bits_by_modulo():
    torch.manual_seed(0)
    _, m = _model()
    x = torch.zeros(2, 1, 128 + fp.E)
    x[1, 0, 3] = 1.0                                           # bit 3 -> chunk 3 only
    a = m.bridge                                               # compare the tokens before the bridge
    m.bridge = torch.nn.Identity()
    t = m.encode(x)
    m.bridge = a
    diff = (t[1] - t[0]).abs().sum(-1)
    assert diff[3] > 0 and diff[torch.arange(17) != 3].sum() == 0


def test_beam_search_through_fp2mol_respects_formula():
    torch.manual_seed(0)
    v, m = _model()
    forms = ["C9H8O4", "C4H9NO"]
    x = torch.rand(2, 1, 128 + fp.E)
    x[:, 0, 128:] = torch.from_numpy(np.log1p(np.stack([mm.formula_vec(f) for f in forms])))
    tgt = torch.from_numpy(np.stack([mm.formula_vec(f)[[mm.ELEM.index(e) for e in mm.HEAVY]] for f in forms]))
    res = mm.beam_search(m, x, torch.zeros(2, 1, dtype=torch.bool), tgt, v.heavy_table(), v.grammar_tables(),
                         beam=6, max_len=40)
    for b, cands in enumerate(res):
        for _, ids in cands:
            heavy = sum(mm.token_heavy(v.itos[i]) for i in ids)
            assert np.array_equal(heavy, tgt[b].numpy())


def test_warm_decoder_copies_decoder_only():
    v, m = _model()
    enc = mm.MS2Mol(len(v.itos), d=32, enc_layers=1, dec_layers=1, heads=4, ff=64, max_len=40, fp_bits=128)
    n = fp.warm_decoder(m, enc.state_dict())
    assert n > 0 and torch.equal(m.out.weight, enc.out.weight) and torch.equal(m.emb.weight, enc.emb.weight)


def test_corrupt_levels():
    np.random.seed(0)
    b = np.zeros(256, np.float32); b[:40] = 1
    freq = np.full(256, 1 / 256)
    clean = fp.corrupt(b, 0.0, freq, clean=0.0)
    assert ((clean > 0.3) == (b > 0)).all()                    # level 0: the true bits, softened
    noisy = [fp.corrupt(b, 0.6, freq, clean=0.0) > 0.3 for _ in range(50)]
    flips = np.mean([(n != (b > 0)).sum() for n in noisy])
    assert 5 < flips < 40                                      # about 0.3 x 40 off plus 0.3 x 40 on, on average


def test_rankings():
    assert fp.unique_order([(-1, "A"), (-0.5, "B"), (-0.2, "A")]) == ["A", "B"]
    assert fp.interleave(["A", "B", "C"], ["B", "D"]) == ["A", "B", "D", "C"]
    assert fp.rrf([["A", "B"], ["B", "C"]], 1)[0] == "B"
    r = fp.mrr_report({"s1": ["X", "T"], "s2": ["T"]}, {"s1": "T", "s2": "T"})
    assert r["mrr25"] == 0.75 and r["top1"] == 0.5
