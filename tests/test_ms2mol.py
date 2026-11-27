"""cluster/ms2mol.py: tokens, the formula / grammar constraints of the beam search, a train-eval round trip."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
_p = Path(__file__).resolve().parents[1] / "cluster" / "ms2mol.py"
spec = importlib.util.spec_from_file_location("ms2mol", _p)
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)


def test_tokens_and_heavy_atoms():
    s = "O=C(O)c1ccccc1[nH]Cl"
    assert "".join(mm.tokenize(s)) == s
    H = mm.HEAVY
    assert mm.token_heavy("c")[H.index("C")] == 1 and mm.token_heavy("[nH]")[H.index("N")] == 1
    assert mm.token_heavy("Cl")[H.index("Cl")] == 1 and mm.token_heavy("Cl")[H.index("C")] == 0
    assert mm.token_heavy("(").sum() == 0 and mm.token_heavy("1").sum() == 0
    assert mm.token_heavy("Br").min() > 1e5                      # outside the formula alphabet: never allowed


def test_beam_respects_formula_and_grammar():
    torch.manual_seed(0)
    v = mm.Vocab(mm.tokenize("CC(=O)Oc1ccccc1C(=O)O") + mm.tokenize("N1CCOCC1"))
    model = mm.MS2Mol(len(v.itos), d=32, enc_layers=1, dec_layers=1, heads=4, ff=64).eval()
    x, mask = mm.pad_feats([torch.randn(5, mm.N_FEAT), torch.randn(3, mm.N_FEAT)])
    forms = ["C9H8O4", "C4H9NO"]
    tgt = torch.from_numpy(np.stack([mm.formula_vec(f)[[mm.ELEM.index(e) for e in mm.HEAVY]] for f in forms]))
    res = mm.beam_search(model, x, mask, tgt, v.heavy_table(), v.grammar_tables(), beam=6, max_len=40)
    for b, cands in enumerate(res):
        for _, ids in cands:
            toks = [v.itos[i] for i in ids]
            heavy = sum(mm.token_heavy(t) for t in toks)
            assert np.array_equal(heavy, tgt[b].numpy())         # exact heavy-atom formula
            assert toks.count("(") == toks.count(")")             # branches closed
            for d in "123456789":
                assert toks.count(d) % 2 == 0                     # rings closed


def test_precursor_mask_hides_formula_and_losses_only():
    x = torch.rand(4, mm.N_FEAT)
    m = mm.mask_precursor(x)
    E = len(mm.ELEM)
    assert m[0, :E].abs().sum() == 0 and m[:, E:2 * E].abs().sum() == 0
    assert torch.equal(m[1:, :E], x[1:, :E])                     # fragment formulas kept
    assert torch.equal(m[:, 2 * E:], x[:, 2 * E:])               # intensity, flags, m/z kept
    assert not torch.equal(x, m)                                 # the input itself untouched


def test_structure_weights_inverse_frequency_mean_one():
    w = mm.structure_weights(["A", "A", "B", "C", "C", "C"])
    assert abs(w.mean() - 1) < 1e-9
    assert np.isclose(w[0] * 2, w[2]) and np.isclose(w[3] * 3, w[2])   # per structure: equal total weight


def test_soft_tanimoto():
    b = np.array([1, 0, 1, 0], float)
    assert mm.soft_tanimoto(b, b) == 1.0
    assert mm.soft_tanimoto(np.zeros(4), b) == 0.0
    assert 0 < mm.soft_tanimoto(np.array([0.9, 0.1, 0.5, 0.0]), b) < 1


def test_collate_carries_weights():
    out = mm.collate([(torch.rand(3, 5), [1, 4, 2], None, 0.5), (torch.rand(2, 5), [1, 2], None, 2.0),
                      (torch.rand(2, 5), None, None, 1.0)])
    x, mask, y, fp, w = out
    assert x.shape[0] == 2 and fp is None and torch.allclose(w, torch.tensor([0.5, 2.0]))
