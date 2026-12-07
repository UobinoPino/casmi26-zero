"""The fingerprint unfolded (MIST): the encoder says the Morgan fingerprint folded first, then twice as many bits at a
time up to the 4,096, every level reading the one before it.

What must hold: folding the 4,096 bits is the Morgan fingerprint of the smaller size (the premise: otherwise the coarse
levels would be targets of no chemistry); a bit of a finer level starts from the logit of the bit it folds into; the
model without the option is the model it was; the recipe trains, logs the levels' loss and rebuilds from its checkpoint.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from casmi26.zero import encoder as zenc
from casmi26.zero import fp as zfp
from casmi26.zero import judge3
from test_zero_frag import frag_world

TINY = dict(d=32, layers=2, heads=2, ff=64, n_freq=8, emb=16, fp_hidden=32, mol_hidden=32, max_tokens=48, max_spec=3,
            k_known=12, k_bank=0, batch=8, warmup=5)
SMILES = ["CC(=O)Oc1ccccc1C(=O)O", "OC(=O)/C=C/c1ccc(O)c(O)c1", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
          "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "CCCCCCCCCCCCCCCC(=O)O", "c1ccc2c(c1)ccc1ccccc12"]


def fold(bits: np.ndarray, size: int) -> np.ndarray:
    """What the loss does to the answer's 4,096 bits for a level of `size` (encoder.losses)."""
    return bits.reshape(len(bits), -1, size).max(1)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return frag_world(tmp_path_factory.mktemp("unfold"), n=120, extra=40, bronze=20)


def test_a_folded_fingerprint_is_the_morgan_fingerprint_of_that_size():
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    bits = np.stack([zfp.unpack(zfp.packed(s)) for s in SMILES])
    assert bits.shape == (len(SMILES), zfp.NBITS) and bits.sum() > 100
    for size in (2048, 1024, 512, 256, 64):
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=zfp.RADIUS, fpSize=size)
        want = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32) for s in SMILES])
        assert np.array_equal(fold(bits, size), want), size
    # and folding twice by halves is folding once by quarters: the levels nest
    assert np.array_equal(fold(fold(bits, 2048), 1024), fold(bits, 1024))


def test_a_bit_starts_from_the_logit_of_the_bit_it_folds_into():
    cfg = zenc.Config(**TINY, unfold=3)
    torch.manual_seed(0)
    model = zenc.build_model(cfg).eval()
    assert model.fp is None and [lv.out_features for lv in model.levels] == [512, 1024, 2048, 4096]
    h = torch.randn(4, cfg.d)
    with torch.no_grad():
        coarse, z = model.fingerprint(h)
        assert [c.shape[-1] for c in coarse] == [512, 1024, 2048] and z.shape == (4, 4096)
        for lv in model.levels[1:]:                       # every finer level says nothing of its own: it is its parent
            lv.weight.zero_(); lv.bias.zero_()
        coarse, z = model.fingerprint(h)
    j = np.arange(4096)
    assert torch.allclose(z, coarse[0][:, j % 512]) and torch.allclose(coarse[2], coarse[0][:, np.arange(2048) % 512])
    # the parent of bit j is the bit of the folded fingerprint that holds it: the same j modulo the size
    bits = np.stack([zfp.unpack(zfp.packed(s)) for s in SMILES])
    parent = fold(bits, 512)
    assert (parent[:, j % 512] >= bits).all()             # a bit that is on has its parent on, as the fold says


def test_the_model_without_the_option_is_the_model_it_was():
    plain = zenc.build_model(zenc.Config(**TINY))
    keys = set(plain.state_dict())
    assert plain.fp is not None and {"fp.0.weight", "fp.2.weight"} <= keys and not any(k.startswith(("levels.", "up.", "fp_in.")) for k in keys)
    unf = zenc.build_model(zenc.Config(**TINY, unfold=2))
    assert not any(k.startswith("fp.") for k in unf.state_dict())
    with pytest.raises(ValueError, match="unfold"):
        zenc.build_model(zenc.Config(**TINY, unfold=zenc.UNFOLD_MAX + 1))
    with pytest.raises(ValueError, match="unfold"):
        zenc.build_model(zenc.Config(**TINY, unfold=-1))
    assert {"fp_in", "levels", "up", "subs", "norm_peak"} <= set(judge3.HEADS)     # X3 starts from the body, never from a head


def test_the_recipe_trains_unfolded_and_the_checkpoint_says_so(world, capsys):
    out = world["cache"].parent / "enc-unfold"
    cfg = zenc.Config(**TINY, unfold=3)
    res = zenc.train(world["cache"], out, "fold", minutes=0, steps=12, workers=0, cfg=cfg, device="cpu", eval_minutes=1e9,
                     select=20, log_every=6)
    assert res["steps"] == 12 and res["cfg"]["unfold"] == 3 and res["panel"]["every"]["n"] > 5
    said = capsys.readouterr().out
    assert "the fingerprint is unfolded: 512, 1,024, 2,048, 4,096 bits" in said and " unf " in said
    state = torch.load(out / "enc_fold.pt", map_location="cpu", weights_only=False)
    model = zenc.build_model(zenc.Config(**state["cfg"]))                         # as the bench and Kaggle build it
    model.load_state_dict(state["model"])
    data = zenc.Data(world["cache"])
    z, e, _ = zenc.embed(model, data, np.arange(5), zenc.Config(**state["cfg"]), torch.device("cpu"), amp=False)
    assert z.shape == (5, zfp.NBITS) and np.isfinite(z).all() and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
    old = {k: v for k, v in state["cfg"].items() if k != "unfold"}
    assert zenc.Config(**old).unfold == 0 and zenc.build_model(zenc.Config(**old)).fp is not None   # a checkpoint from before


def test_the_unfolding_and_the_substructure_head_go_together(world, tmp_path):
    from casmi26.zero import subs

    labels = tmp_path / "subs"
    subs.run(world["cache"], world["folds"], labels, procs=1, limit=60)
    cfg = zenc.Config(**TINY, unfold=2, subs_weight=0.5)
    res = zenc.train(world["cache"], tmp_path / "both", "fold", minutes=0, steps=6, workers=0, cfg=cfg, device="cpu",
                     eval_minutes=1e9, select=20, log_every=3, subs=labels)
    assert res["steps"] == 6 and res["cfg"]["unfold"] == 2 and res["cfg"]["subs_weight"] == 0.5
    model = zenc.build_model(cfg).eval()
    data = zenc.Data(world["cache"])
    data.read_subs(labels)
    rng = np.random.default_rng(0)
    rows = [r for r in range(len(data.off) - 1) if data.off[r + 1] - data.off[r] > 4][:3]
    b = {k: torch.from_numpy(v) for k, v in zenc.collate([data.tokens(np.array([r]), cfg, rng) for r in rows]).items()}
    with torch.no_grad():
        out = zenc.run_model(model, b, peaks=True, levels=True)
    assert set(out[3]) == {"peaks", "levels"} and [c.shape[-1] for c in out[3]["levels"]] == [1024, 2048]
