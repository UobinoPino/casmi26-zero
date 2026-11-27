"""The variant kernels are generated from kaggle/submit (scripts/make_kernels.py)."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_kernels", ROOT / "scripts" / "make_kernels.py")
make_kernels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_kernels)


def constants(code: str) -> dict:
    out = {}
    for node in ast.parse(code).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        if isinstance(target, ast.Name) and target.id.isupper() and node.value is not None:
            try:
                out[target.id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


@pytest.mark.parametrize("name", sorted(make_kernels.VARIANTS))
def test_variant_is_up_to_date(name):
    code, meta = make_kernels.render(name)
    folder = ROOT / "kaggle" / name
    assert (folder / "submit.py").read_text() == code, "run scripts/make_kernels.py"
    assert json.loads((folder / "kernel-metadata.json").read_text()) == json.loads(meta)


@pytest.mark.parametrize("name", sorted(make_kernels.VARIANTS))
def test_variant_changes_only_its_constants(name):
    base = constants((ROOT / "kaggle" / "submit" / "submit.py").read_text())
    variant = constants(make_kernels.render(name)[0])
    changed = {k for k in base if base[k] != variant[k]}
    assert changed == set(make_kernels.VARIANTS[name]["set"])
    assert base["ENGINE_B"] is False and base["PUBCHEM_GATE"] is False and base["RANKER"] == ""



@pytest.mark.parametrize("k", range(make_kernels.FOLDS))
def test_fold_kernel_is_up_to_date(k):
    code, meta = make_kernels.render_fold(k)
    folder = ROOT / "kaggle" / f"train-fp-fold{k}"
    assert (folder / "train_fp.py").read_text() == code, "run scripts/make_kernels.py"
    assert json.loads((folder / "kernel-metadata.json").read_text()) == json.loads(meta)
    ast.parse(code)
    assert f"FOLD = {k}\n" in code and '"--no-ce"' in code and json.loads(meta)["enable_gpu"]
    assert json.loads(meta)["id"].endswith(f"casmi26-train-fp-fold{k}")


def test_encoder_probes_attach_the_right_encoders():
    def sources(name):
        return json.loads(make_kernels.render(name)[1])["kernel_sources"]

    base = sources("submit-fusion-c2")
    assert sources("submit-fusion-c2-folds") == base + make_kernels.FOLD_ENCODERS
    assert sources("submit-ours-c2-folds") == sources("submit-ours-c2") + make_kernels.FOLD_ENCODERS
    swap = [make_kernels.FOLD_ENCODERS[0], make_kernels.FP_SINGLE]
    assert sources("submit-fusion-c2-swap") == sources("submit-ours-c2-swap") == swap
    for name in ("submit-ours-c2", "submit-ours-c2-folds", "submit-ours-c2-swap"):
        assert "ENGINE_B" not in make_kernels.VARIANTS[name]["set"]  # our list alone


@pytest.mark.parametrize("name", sorted(make_kernels.V29_VARIANTS))
def test_v29_variant_is_up_to_date(name):
    code, meta = make_kernels.render_v29(name)
    folder = ROOT / "kaggle" / name
    assert (folder / "submit.py").read_text() == code, "run scripts/make_kernels.py"
    assert json.loads((folder / "kernel-metadata.json").read_text()) == json.loads(meta)
    c = constants(code)
    assert c["FINAL"] in ("A", "consensus") and set(c["WEIGHTS"]) == {"A", "B", "C", "ours"}
    base = constants((make_kernels.V29_BASE / "submit.py").read_text())
    changed = {k for k in base if base[k] != c.get(k)}
    assert changed <= {"VARIANT", "FINAL", "WEIGHTS", "ENGINE_POP_MU"}


def test_v29_kernel_attaches_every_input():
    meta = json.loads((make_kernels.V29_BASE / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] and not meta["enable_internet"]
    need = {"casmi26-v4b-models", "casmi26-v3-models", "casmi26-v2-pool", "casmi26-pubchem-tier",
            "casmi26-iceberg", "casmi26-glacier", "casmi26-fpnet-full1",
            "casmi26-pubchem-popularity-prior", "casmi26-fp-models-v2", "casmi26-ranker-features",
            "casmi26-simulated-ranker-rows", "coconut-casmi26-candidates", "chebi-lipidmaps-casmi26",
            "casmi26-code", "casmi26-wheels", "casmi26-coconut", "casmi26-pubchem"}  # fmt: skip
    assert need == {d.split("/")[1] for d in meta["dataset_sources"]}
    code = (make_kernels.V29_BASE / "submit.py").read_text()
    ast.parse(code)
    for label in ("v4b engine", "ICEBERG", "GLACIER", "full1 FPNet", "popularity manifest"):
        assert f'"{label}"' in code  # the preflight checks it


@pytest.mark.parametrize("name", sorted(make_kernels.V4B_VARIANTS))
def test_v4b_variant_is_up_to_date(name):
    code, meta = make_kernels.render_v4b(name)
    folder = ROOT / "kaggle" / name
    assert (folder / "submit.py").read_text() == code, "run scripts/make_kernels.py"
    assert json.loads((folder / "kernel-metadata.json").read_text()) == json.loads(meta)
    c = constants(code)
    base = constants((make_kernels.V4B_BASE / "submit.py").read_text())
    assert {k for k in base if base[k] != c.get(k)} <= {"VARIANT", "OURS_W", "OURS_MODE", "GL_MH", "NO_GEN", "SET", "PROBE"}
    assert c["PROBE"] == (name.rsplit("-probe-", 1)[1] if "-probe-" in name else "")
    assert c["OURS_MODE"] in ("consensus", "engine") and 0 < c["OURS_W"] <= 1
    assert json.loads(meta)["enable_gpu"] and "fusion_core" in code  # ship.sh picks check_v4b by this name


def test_v4b_base_is_the_public_notebook():
    """The template's settings are the 0.409 notebook's: its config cell and the five values of its version."""
    code = (make_kernels.V4B_BASE / "submit.py").read_text()
    c = constants(code)
    assert c["OURS_W"] == 0 and c["GL_MH"] is False and c["SET"] == {}
    for text in ('"POP_MU": 0.25', '"FRAG_LAM": 0.5', '"FRAG_MODE": "gap"', '"ICE_LAM_LIB": 0.0', '"GL_LAM_LIB": 0.0',
                 'FP_BANK="full1"', "FUSE_ALPHA=0.6, FUSE_KRR=3.0, FUSE_N=40", "ICE_BUDGET=5400", "GL_BUDGET=4000"):
        assert text in code, text
    for text in ('"USE_EXTLIB": False', '"LIB_PROTECT": False', '"USE_FIORA": False',  # the later notebooks' stages: off
                 '"PC_JOIN_N": 0', '"PC_PROMOTE_S": None', '"PC_PROMOTE_REL": None'):
        assert text in code, text


def test_v4b_stage_variants_attach_their_datasets():
    """A variant that switches the ExtLib or FIORA stage on attaches its dataset, and no other variant does."""
    plain = json.loads((make_kernels.V4B_BASE / "kernel-metadata.json").read_text())["dataset_sources"]
    for name in make_kernels.V4B_VARIANTS:
        code, meta = make_kernels.render_v4b(name)
        sources, cfg = json.loads(meta)["dataset_sources"], constants(code)["SET"]
        assert (make_kernels.EXTLIB in sources) == cfg.get("USE_EXTLIB", False), name
        assert (make_kernels.FIORA in sources) == cfg.get("USE_FIORA", False), name
        assert (make_kernels.DREAMS in sources) == cfg.get("SAFE_TAIL", False), name
        assert sources[: len(plain)] == plain and len(sources) == len(set(sources))
        if cfg.get("USE_FIORA"):
            assert cfg["FIORA_LAM_LIB"] == 0.0  # no forward model on a library hit, as for ICEBERG and GLACIER
    on = [n for n in make_kernels.V4B_VARIANTS if make_kernels.V4B_DATASETS.get(n)]
    assert on == ["submit-v4b-ours-glmh-ext", "submit-v4b-ours-glmh-ext-fiora", "submit-v4b-ours-glmh-join-safetail"]
    on += ["submit-v4b-ours-glmh-join", "submit-v4b-ours-glmh-promote", "submit-v4b-ours-glmh-join-promote",
           "submit-v4b-ours-glmh-noice", "submit-v4b-ours-glmh-join-ours", "submit-v4b-ours-glmh-join-surr",
           "submit-v4b-ours-glmh-join-gen20", "submit-v4b-ours-glmh-join-gen30", "submit-v4b-ours-glmh-join-nogen",
           "submit-v4b-ours-glmh-join-safetail", "submit-v4b-ours-glmh-join-titan-eng", "submit-v4b-ours-glmh-join-titan-fuse"]
    for n in make_kernels.V4B_VARIANTS:  # everything since the join is the 0.421 kernel plus something
        if "-join-" in n and "promote" not in n:
            a = constants(make_kernels.render_v4b(n)[0])
            assert {k: a["SET"][k] for k in ("PC_JOIN_N", "PC_JOIN_MAX_LIB")} == {"PC_JOIN_N": 50, "PC_JOIN_MAX_LIB": 0.7}, n
            assert ("-probe-" in n) == (a["SET"] == {"PC_JOIN_N": 50, "PC_JOIN_MAX_LIB": 0.7} and a["PROBE"] != ""), n
    join = constants(make_kernels.render_v4b("submit-v4b-ours-glmh-join")[0])["SET"]
    assert join == {"PC_JOIN_N": 50, "PC_JOIN_MAX_LIB": 0.7}  # the 0.420 notebook's two values
    both = constants(make_kernels.render_v4b("submit-v4b-ours-glmh-join-promote")[0])["SET"]
    assert both == dict(join, PC_PROMOTE_S=6.0)
    for n in on:  # they are the 0.414 kernel plus SET
        a, b = constants(make_kernels.render_v4b(n)[0]), constants(make_kernels.render_v4b("submit-v4b-ours-glmh")[0])
        assert {k for k in a if a[k] != b[k]} == {"VARIANT", "SET"} | ({"NO_GEN"} if n.endswith("-nogen") else set())
    for text in ('"PC_JOIN_OURS": 0', '"ICE_SURROGATE": False', 'PROBE = ""'):
        assert text in (make_kernels.V4B_BASE / "submit.py").read_text(), text
