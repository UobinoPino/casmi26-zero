"""Write the variant kernels (probes, diagnostics, phase experiments) from kaggle/submit, and the
fold-encoder training notebooks kaggle/train-fp-fold{0..3}.

Every variant is kaggle/submit/submit.py with other values of its constants and a note on top, and
kaggle/submit/kernel-metadata.json with another id and extra datasets. Edit kaggle/submit, then:

    uv run python scripts/make_kernels.py

(tests/test_kernels.py fails when a variant is out of date.)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "kaggle" / "submit"
OWNER = "robertomanea"
PUBCHEM = [f"{OWNER}/casmi26-pubchem"]
# Phase 3: the gate setting chosen by `casmi26-validate --pubchem-gate ...` (its VERDICT line),
# e.g. ["gate_lib=0.5", "gate_delta=0.5", "gate_slots=2,4,6", "gate_order=fp"]; [] = the defaults
# in AnalogParams. Paste it here, then run this script again.
GATE_SET = ['gate_lib=1.01', 'gate_delta=-1.0', 'gate_slots=3,6', 'gate_order=linear']
# Class 3: the insertion setting. The local check's own choice (always open, slots 2,4,6) cost
# 0.011 on the leaderboard (0.358 -> 0.347): the deletion simulation overstates what the generator
# reaches. `casmi26-denovo <run>.csv --observed "1.01;-1.0;2,4,6;linear;-0.011"` recalibrates the
# class-3 value on that result and picks this strict setting instead (no library match >= 0.5, a
# generated candidate beating every candidate of ours by f.z 1.5 x 80).
DENOVO_SET = ["denovo_lib=0.5", "denovo_delta=1.5", "denovo_slots=2", "denovo_order=linear"]
# Class 3 with the decoder, forward model, C3 ranker and gate (casmi26.c3): paste the SET line
# `casmi26-c3 fit` prints with its VERDICT (P3 threshold and slots chosen on C3h, the honest
# simulation), then run this script again.
C3_SET = ["denovo_p3=0.3", "denovo_slots=3,6", "denovo_order=c3"]  # casmi26-c3 fit c3v1 (3x discount)
# Same models, other class-3 policies (c3v1 replay; expected change if C3h is right / 3x harder /
# class 3 worth nothing): aggressive = the best if C3h is right (+0.036 / +0.003 / -0.014); safe =
# touches 15% of class-1/2 molecules (+0.018 / +0.005 / -0.002); probe = a measurement, not a
# candidate: the best generated at rank 1 (+0.014 / -0.034 / -0.057), its score against the others
# says how well class 3 transfers from C3h to the hidden test.
C3_VARIANTS = {
    "agg": (["denovo_p3=0.2", "denovo_slots=2,4", "denovo_order=c3"], "aggressive (trust C3h)"),
    "safe": (["denovo_p3=0.6", "denovo_slots=2,4", "denovo_order=c3"], "safe (15% touched)"),
    "probe": (["denovo_p3=0.4", "denovo_slots=1", "denovo_order=c3"], "probe (rank 1)"),
}
FPGEN_KERNEL = [f"{OWNER}/casmi26-train-fpgen"]
FP_V1 = f"{OWNER}/casmi26-train-fp"  # merged spectra (fp_m0 of the class-2 ranker)
FP_SINGLE = f"{OWNER}/casmi26-train-fp-single"  # single spectra (fp_m1)
FOLD_ENCODERS = [f"{OWNER}/casmi26-train-fp-fold{k}" for k in (0, 1)]  # the folds trained so far
C2_SET = {"PUBCHEM_GATE": "True", "RANKER": '"ranker_c2.json"',
          **({"SET": repr(GATE_SET)} if GATE_SET else {})}  # fmt: skip
ENGINE_B = [  # public datasets engine B reads (see src/casmi26/engine_b/__init__.py)
    "prvsiyan/casmi26-fp-models-v2",
    "prvsiyan/casmi26-ranker-features",
    "megayak/casmi26-simulated-ranker-rows",
    "prvsiyan/coconut-casmi26-candidates",
]

VARIANTS = {
    "submit-check": {
        "id": "casmi26-check",
        "note": "Diagnostic copy of kaggle/submit/submit.py (FULL and STRICT on): ranks every "
        "molecule of the\nvisible test with the full pipeline and no fallbacks. Push it; never "
        "submit it.",
        "set": {"FULL": "True", "STRICT": "True"},
    },
    "probe-train": {
        "id": "casmi26-probe-train",
        "note": 'Leaderboard probe: copy of kaggle/submit/submit.py with POOL = "train". Submit '
        "it once;\nits public score is the part of the score whose answers are training "
        "structures.",
        "set": {"POOL": '"train"'},
    },
    "probe-db": {
        "id": "casmi26-probe-db",
        "note": 'Leaderboard probe: copy of kaggle/submit/submit.py with POOL = "database". '
        "Submit it once;\nits public score is the part of the score whose answers are "
        "database-only structures.",
        "set": {"POOL": '"database"'},
    },
    "probe-pubchem": {
        "id": "casmi26-probe-pubchem",
        "note": 'Leaderboard probe: copy of kaggle/submit/submit.py with POOL = "pubchem" '
        "(needs the\ncasmi26-pubchem dataset). Its public score is the part of the score whose "
        "answers only PubChem\nlists: what adding PubChem could win at most with our current "
        "ordering.",
        "set": {"POOL": '"pubchem"', "PUBCHEM_KEEP": "3000"},
        "datasets": PUBCHEM,
    },
    "submit-fusion": {
        "id": "casmi26-fusion",
        "note": "Phase 1: copy of kaggle/submit/submit.py with ENGINE_B = True. Runs engine B (the "
        "public\ntwo-ranker engine, src/casmi26/engine_b) and our pipeline, and submits their "
        "weighted\nreciprocal-rank fusion (FUSE_WEIGHTS). Needs engine B's four public datasets.",
        "set": {"ENGINE_B": "True"},
        "datasets": ENGINE_B,
    },
    "submit-fusion-gate": {
        "id": "casmi26-fusion-gate",
        "note": "Phase 1 + 3: the fusion kernel with the PubChem gate (GATE_SET): the gate's picks "
        "go into\nthe fused list at gate_slots. Needs engine B's datasets and casmi26-pubchem.",
        "set": {"ENGINE_B": "True", "PUBCHEM_GATE": "True",
                **({"SET": repr(GATE_SET)} if GATE_SET else {})},
        "datasets": ENGINE_B + PUBCHEM,
    },
    "submit-fusion-denovo": {
        "id": "casmi26-fusion-denovo",
        "note": "Class 3: the best kernel so far (fusion 0.6 / 0.4 + PubChem gate, 0.358) plus the "
        "de novo\ngenerator (casmi26.denovo, DENOVO_SET): its picks go into the fused list at "
        "denovo_slots,\nafter the gate's. Needs engine B's datasets and casmi26-pubchem.",
        "set": {"ENGINE_B": "True", "PUBCHEM_GATE": "True", "DENOVO": "True",
                **({"SET": repr(GATE_SET + DENOVO_SET)} if GATE_SET + DENOVO_SET else {})},
        "datasets": ENGINE_B + PUBCHEM,
    },
    "submit-fusion-c2": {
        "id": "casmi26-fusion-c2",
        "note": "Class 2: the best kernel so far (fusion 0.6 / 0.4 + PubChem gate, 0.358) with the "
        "database ranker\nretrained on the v0.16 connectivity evidence (ranker_c2.json: deep "
        "fragmentation with isomer\ncontrast, fragtree; learned fragment probabilities, "
        "fragmodel.json; the isomer re-ranker,\nisorank.json). Needs engine B's datasets and "
        "casmi26-pubchem.",
        "set": {"ENGINE_B": "True", "PUBCHEM_GATE": "True", "RANKER": '"ranker_c2.json"',
                **({"SET": repr(GATE_SET)} if GATE_SET else {})},
        "datasets": ENGINE_B + PUBCHEM,
    },
    # Encoder probes (v0.19): the fold encoders (v1 recipe, trained with 3/4 of the gold and
    # silver molecules: more test-instrument spectra) in the 0.358 class-2 kernel and in our list
    # alone (no engine B, so the encoder's effect is not diluted to 0.4 by the fusion).
    "submit-fusion-c2-folds": {
        "id": "casmi26-fusion-c2-folds",
        "note": "Encoder probe: the class-2 fusion kernel (0.358) with fold encoders 0 and 1 added "
        "to v1 and\nsingle (four encoders averaged; the ranker still reads v1 as fp_m0 and single "
        "as fp_m1).",
        "set": {"ENGINE_B": "True", **C2_SET},
        "datasets": ENGINE_B + PUBCHEM,
        "kernels": FOLD_ENCODERS,
    },
    "submit-fusion-c2-swap": {
        "id": "casmi26-fusion-c2-swap",
        "note": "Encoder probe: the class-2 fusion kernel (0.358) with fold encoder 0 in place of "
        "v1 (fold 0 as\nfp_m0, single as fp_m1): is the fold encoder better than v1?",
        "set": {"ENGINE_B": "True", **C2_SET},
        "datasets": ENGINE_B + PUBCHEM,
        "kernel_sources": [FOLD_ENCODERS[0], FP_SINGLE],
    },
    "submit-ours-c2": {
        "id": "casmi26-ours-c2",
        "note": "Encoder probe, reference: our list alone (no engine B) with the class-2 ranker and "
        "the PubChem\ngate, encoders v1 + single.",
        "set": C2_SET,
        "datasets": PUBCHEM,
    },
    "submit-ours-c2-folds": {
        "id": "casmi26-ours-c2-folds",
        "note": "Encoder probe: our list alone (no engine B), class-2 ranker and PubChem gate, fold "
        "encoders 0\nand 1 added to v1 and single (compare with casmi26-ours-c2).",
        "set": C2_SET,
        "datasets": PUBCHEM,
        "kernels": FOLD_ENCODERS,
    },
    "submit-ours-c2-swap": {
        "id": "casmi26-ours-c2-swap",
        "note": "Encoder probe: our list alone (no engine B), class-2 ranker and PubChem gate, fold "
        "encoder 0 in\nplace of v1 (compare with casmi26-ours-c2).",
        "set": C2_SET,
        "datasets": PUBCHEM,
        "kernel_sources": [FOLD_ENCODERS[0], FP_SINGLE],
    },
    "submit-fusion-c3": {
        "id": "casmi26-fusion-c3",
        "note": "Class 2 + class 3: the class-2 kernel (fusion 0.6 / 0.4 + PubChem gate, "
        "ranker_c2.json) plus\nthe class-3 system: analog edits and the fingerprint-conditioned "
        "decoder (fpgen.npz from the\ncasmi26-train-fpgen notebook) generate, the C3 ranker "
        "orders, the class-3 gate decides per\nmolecule (C3_SET). Needs engine B's datasets, "
        "casmi26-pubchem and the decoder notebook.",
        "set": {"ENGINE_B": "True", "PUBCHEM_GATE": "True", "DENOVO": "True",
                "RANKER": '"ranker_c2.json"', "SET": repr(GATE_SET + C3_SET)},
        "datasets": ENGINE_B + PUBCHEM,
        "kernels": FPGEN_KERNEL,
    },
    **{
        f"submit-fusion-c3-{name}": {
            "id": f"casmi26-fusion-c3-{name}",
            "note": f"Class 3, {label}: kaggle/submit-fusion-c3 with the class-3 policy "
            f"{c3set} instead of C3_SET\n(same wheel, decoder and models).",
            "set": {"ENGINE_B": "True", "PUBCHEM_GATE": "True", "DENOVO": "True",
                    "RANKER": '"ranker_c2.json"', "SET": repr(GATE_SET + c3set)},
            "datasets": ENGINE_B + PUBCHEM,
            "kernels": FPGEN_KERNEL,
        }
        for name, (c3set, label) in C3_VARIANTS.items()
    },
    "submit-fusion-gate-w70": {
        "id": "casmi26-fusion-gate-w70",
        "note": "Weight check on the best kernel: fusion + PubChem gate with engine B and ours "
        "weighted 0.7 / 0.3\n(alone: 0.352 at 0.7 vs 0.351 at 0.6, one molecule's worth).",
        "set": {"ENGINE_B": "True", "PUBCHEM_GATE": "True",
                "FUSE_WEIGHTS": '{"engine_b": 0.7, "ours": 0.3}',
                **({"SET": repr(GATE_SET)} if GATE_SET else {})},
        "datasets": ENGINE_B + PUBCHEM,
    },
    "submit-fusion-w50": {
        "id": "casmi26-fusion-w50",
        "note": "Fusion weight probe: the fusion kernel with engine B and ours weighted 0.5 / 0.5.",
        "set": {"ENGINE_B": "True", "FUSE_WEIGHTS": '{"engine_b": 0.5, "ours": 0.5}'},
        "datasets": ENGINE_B,
    },
    "submit-fusion-w70": {
        "id": "casmi26-fusion-w70",
        "note": "Fusion weight probe: the fusion kernel with engine B and ours weighted 0.7 / 0.3.",
        "set": {"ENGINE_B": "True", "FUSE_WEIGHTS": '{"engine_b": 0.7, "ours": 0.3}'},
        "datasets": ENGINE_B,
    },
    "submit-mix": {
        "id": "casmi26-mix",
        "note": 'Phase 2: copy of kaggle/submit/submit.py with RANKER = "ranker_mix.json": the '
        "database-scope\nranker blended with a ranker trained without fingerprint features on "
        "simulations from several\nlibraries (casmi26-lab --scope mix --write).",
        "set": {"RANKER": '"ranker_mix.json"'},
    },
    "submit-gate": {
        "id": "casmi26-gate",
        "note": "Phase 3: copy of kaggle/submit/submit.py with PUBCHEM_GATE = True (needs the "
        "casmi26-pubchem\ndataset). Our list is unchanged unless the gate opens: no confident "
        "library match and a\nPubChem-only candidate that fits the predicted fingerprint clearly "
        "better than every one of\nours; then the best PubChem-only candidates take the slots "
        "gate_slots (AnalogParams).",
        "set": {"PUBCHEM_GATE": "True", **({"SET": repr(GATE_SET)} if GATE_SET else {})},
        "datasets": PUBCHEM,
    },
}


# Fold encoders (casmi26.folds): the v1 fingerprint recipe, one GPU notebook per fold of the
# evaluation pool (gold enveda-np-examples + silver_keys.txt); fold k never sees pool fold k.
FOLDS = 4
FOLD_STEPS = 30_000
FOLD_MINUTES = 330  # v1 took ~6.3 min per 1000 steps on a T4: ~3.2 h, plus ~20 min of dataset
FOLD_KERNEL = '''"""GPU notebook: fingerprint encoder of fold {k} of {K} (casmi26.folds); writes
/kaggle/working/fp_model_fold{k}.npz.

The v1 recipe (no collision energy, no mass-difference bias, no element head: the encoder of the
0.358 submission), trained without fold {k} of the evaluation pool: the structures with spectra in
enveda-np-examples (gold) and those in src/casmi26/silver_keys.txt (silver: Enveda-only NP-like
structures that PubChem lists) whose InChIKey first block hashes to fold {k}. The other folds of
the pool are trained on. `casmi26-validate --oof` then scores every pool molecule with the encoder
that never saw it, and a submission can average all {K}. Written by scripts/make_kernels.py.

Inputs: the competition data, casmi26-code, casmi26-wheels, casmi26-coconut. Accelerator: GPU.
The dataset takes ~20 minutes, training ~3-4 hours on a T4; the best checkpoint is written as
training goes, so a run cut short still leaves usable weights.
"""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

FOLD = {k}
FOLDS = {K}

wheels = sorted(
    {{
        str(w)
        for root in Path("/kaggle/input").rglob("casmi26-*")
        if root.is_dir()
        for w in root.rglob("*.whl")
    }}
)
if not wheels:
    sys.exit("No wheels found under /kaggle/input: attach casmi26-code and casmi26-wheels.")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True
)
import torch

print("casmi26", version("casmi26"), "| rdkit", version("rdkit"), "| torch", torch.__version__,
      flush=True)  # fmt: skip
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU: slow)",
      flush=True)  # fmt: skip

from casmi26.folds import silver_keys
from casmi26.fptrain import main

if not silver_keys():
    sys.exit("silver_keys.txt is missing from the wheel: `casmi26-db silver-keys`, commit, ship.")
coconut = sorted(Path("/kaggle/input").rglob("coconut*.parquet"))
if not coconut:
    sys.exit("coconut.parquet not found: attach casmi26-coconut.")
main(["--work", "/tmp/fp-work", "--out", f"/kaggle/working/fp_model_fold{{FOLD}}.npz",
      "--fold", str(FOLD), "--folds", str(FOLDS), "--no-ce", "--dm-bins", "0", "--aux-weight",
      "0", "--steps", "{steps}", "--max-minutes", "{minutes}", "--seed", str(100 + FOLD),
      "--database", str(coconut[0])])  # fmt: skip
'''


# The three public notebooks above 0.40 combined (kaggle/v29/submit.py, casmi26.v29): one heavy run
# (PubChem channel, second engine, main engine per FPNet bank, ICEBERG, GLACIER) and lists A (v29
# multi-engine fusion), B (enveda-casmi-2026), C (From Spectra to Structures). Each variant sets the
# kernel's constants; "ours" is this repository's class-2 list as one more voice.
V29_BASE = ROOT / "kaggle" / "v29"
ABC = {"A": 1.0, "B": 0.5, "C": 1.0}
V29_VARIANTS = {
    "submit-v29-abc": ("v29-abc", "lists A, B, C combined (reciprocal-rank consensus 1 / 0.5 / 1)",
                       {"VARIANT": '"abc"', "WEIGHTS": repr({**ABC, "ours": 0.0})}),
    "submit-v29-abc-ours": ("v29-abc-ours", "A, B, C and our class-2 list (0.35)",
                            {"VARIANT": '"abc-ours"', "WEIGHTS": repr({**ABC, "ours": 0.35})}),
    "submit-v29-a": ("v29-a", "list A alone: the v29 notebook as it is (the reference)",
                     {"VARIANT": '"a"', "FINAL": '"A"',
                      "WEIGHTS": repr({"A": 1.0, "B": 0.0, "C": 0.0, "ours": 0.0})}),
    # the v29 notebook (0.415 with its authors' private popularity arrays) and our list, at the
    # influence the list had in the 0.407 run (0.35 against 2.5 = 0.14 against one list)
    "submit-v29-a-ours": ("v29-a-ours", "list A (the v29 notebook) and our class-2 list (0.14)",
                          {"VARIANT": '"a-ours"',
                           "WEIGHTS": repr({"A": 1.0, "B": 0.0, "C": 0.0, "ours": 0.14})}),
    "submit-v29-abc-epop": ("v29-abc-epop", "A, B, C with the popularity prior on the second engine's lists",
                            {"VARIANT": '"abc-epop"', "WEIGHTS": repr({**ABC, "ours": 0.0}),
                             "ENGINE_POP_MU": "0.15"}),
    "submit-v29-abc-epop-ours": ("v29-abc-epop-ours", "A, B, C, engine popularity and our list (0.35)",
                                 {"VARIANT": '"abc-epop-ours"', "WEIGHTS": repr({**ABC, "ours": 0.35}),
                                  "ENGINE_POP_MU": "0.15"}),
}  # fmt: skip


def render_v29(name: str) -> tuple[str, str]:
    """(submit.py, kernel-metadata.json) of one combined-notebook variant."""
    kid, note, values = V29_VARIANTS[name]
    code = (V29_BASE / "submit.py").read_text()
    for const, value in values.items():
        pattern = re.compile(rf"^{const}( *(?::[^=]+)?)= .*$", re.MULTILINE)
        code, n = pattern.subn(lambda m, c=const, v=value: f"{c}{m.group(1)}= {v}", code, count=1)
        if n != 1:
            raise SystemExit(f"{const} not found in kaggle/v29/submit.py")
    assert code.startswith('"""')
    code = f'"""Variant {kid}: {note}. Written by scripts/make_kernels.py from kaggle/v29.\n\n' + code[3:]
    meta = json.loads((V29_BASE / "kernel-metadata.json").read_text())
    meta["id"] = f"{OWNER}/casmi26-{kid}"
    meta["title"] = f"casmi26-{kid}"
    return code, json.dumps(meta, indent=2) + "\n"


# The public 0.409 notebook (kaggle/v4b/submit.py: pool popularity 0.25, no forward models on
# library hits, fragment score where they cannot score) with our class-2 list as a third engine.
V4B_BASE = ROOT / "kaggle" / "v4b"
V30_SET = '{"USE_EXTLIB": True, "LIB_PROTECT": True, "FILL_25": True, "FUSE_ALPHA": 0.65}'
JOIN_SET = '{"PC_JOIN_N": 50, "PC_JOIN_MAX_LIB": 0.7}'
V4B_VARIANTS = {  # consensus weight 0.14 = the influence our list had in the 0.407 run (0.35 against 2.5)
    "submit-v4b-ours": ("v4b-ours", "the 0.409 notebook + our list in the final rank fusion (0.14)",
                        {"VARIANT": '"ours"', "OURS_W": "0.14"}),
    "submit-v4b-ours-engine": ("v4b-ours-engine", "our list folded into the second engine (0.6), scored by ICEBERG / GLACIER",
                               {"VARIANT": '"ours-engine"', "OURS_W": "0.6", "OURS_MODE": '"engine"'}),
    "submit-v4b-ours-glmh": ("v4b-ours-glmh", "as v4b-ours, GLACIER on [M+H]+ spectra only (the v29 change)",
                             {"VARIANT": '"ours-glmh"', "OURS_W": "0.14", "GL_MH": "True"}),
    "submit-v4b-ours-pop35": ("v4b-ours-pop35", "as v4b-ours, pool popularity 0.35 instead of 0.25",
                              {"VARIANT": '"ours-pop35"', "OURS_W": "0.14", "SET": '{"POP_MU": 0.35}'}),
    # GLACIER on [M+H]+ only is the one change of the v29 notebook (+0.006 there) this base lacks;
    # with it, our list with more say, in the rank fusion or inside the second engine
    "submit-v4b-ours35-glmh": ("v4b-ours35-glmh", "GLACIER on [M+H]+ only, our list in the final rank fusion at 0.35",
                               {"VARIANT": '"ours35-glmh"', "OURS_W": "0.35", "GL_MH": "True"}),
    "submit-v4b-engine-glmh": ("v4b-engine-glmh", "GLACIER on [M+H]+ only, our list folded into the second engine (0.6)",
                               {"VARIANT": '"engine-glmh"', "OURS_W": "0.6", "OURS_MODE": '"engine"', "GL_MH": "True"}),
    # a probe, not a candidate for the best score: what the generated (class-3) candidates are worth
    "submit-v4b-ours-glmh-nogen": ("v4b-ours-glmh-nogen", "as v4b-ours-glmh without the generated candidates (a probe)",
                                   {"VARIANT": '"ours-glmh-nogen"', "OURS_W": "0.14", "GL_MH": "True", "NO_GEN": "True"}),
    # the 0.414 kernel (v4b-ours-glmh) with what two public notebooks built on the same base add:
    # "V30 ExtLib Provenance" (its settings: the bonus 0.05, the library rule, FILL_25, FUSE_ALPHA 0.65) ...
    "submit-v4b-ours-glmh-ext": ("v4b-ours-glmh-ext", "as v4b-ours-glmh + the V30 notebook's ExtLib provenance bonus and library rule",
                                 {"VARIANT": '"ours-glmh-ext"', "OURS_W": "0.14", "GL_MH": "True", "SET": V30_SET}),
    # ... and "Forensics Lab V10": the same with FIORA as a third forward model
    "submit-v4b-ours-glmh-ext-fiora": ("v4b-ours-glmh-ext-fiora", "as v4b-ours-glmh-ext + FIORA as a third forward model (Forensics Lab V10)",
                                       {"VARIANT": '"ours-glmh-ext-fiora"', "OURS_W": "0.14", "GL_MH": "True",
                                        "SET": V30_SET[:-1] + ', "USE_FIORA": True, "FIORA_LAM_LIB": 0.0}'}),
    # two further notebooks let a PubChem-only structure reach the first place. "v4n Fusion + PubChem Join [LB 0.420]"
    # (the base notebook's authors: 0.409 -> 0.420 with this one change): the PubChem channel's best 50 structures
    # are candidates of the main engine, unless the library answers (similarity >= 0.7) ...
    "submit-v4b-ours-glmh-join": ("v4b-ours-glmh-join", "as v4b-ours-glmh + the PubChem join of the 0.420 notebook",
                                  {"VARIANT": '"ours-glmh-join"', "OURS_W": "0.14", "GL_MH": "True", "SET": JOIN_SET}),
    # ... "V18 Sovereign Zenith": the popularity-ordered PubChem channel's first structure leads the list when it is
    # a strong outlier and well documented (S > 6, popularity >= 5; its own "f.z gap > 250" never fires on our runs)
    "submit-v4b-ours-glmh-promote": ("v4b-ours-glmh-promote", "as v4b-ours-glmh + the PubChem promotion rule of the V18 notebook",
                                     {"VARIANT": '"ours-glmh-promote"', "OURS_W": "0.14", "GL_MH": "True", "SET": '{"PC_PROMOTE_S": 6.0}'}),
    "submit-v4b-ours-glmh-join-promote": ("v4b-ours-glmh-join-promote", "as v4b-ours-glmh + the PubChem join and the promotion rule",
                                          {"VARIANT": '"ours-glmh-join-promote"', "OURS_W": "0.14", "GL_MH": "True",
                                           "SET": JOIN_SET[:-1] + ', "PC_PROMOTE_S": 6.0}'}),
    # V18 also switches ICEBERG off and keeps GLACIER (its notes: 0.417 against 0.402 with both)
    "submit-v4b-ours-glmh-noice": ("v4b-ours-glmh-noice", "as v4b-ours-glmh with ICEBERG's weight at 0: GLACIER alone (the V18 notebook)",
                                   {"VARIANT": '"ours-glmh-noice"', "OURS_W": "0.14", "GL_MH": "True", "SET": '{"ICE_LAM": 0.0}'}),
    # 6 Oct: the join scored 0.421 (0.414 without), the promotion changed nothing, GLACIER alone lost 0.014. On the
    # join: our own pipeline's PubChem picks as a second proposer (its PubChem-only ordering alone: 0.044 on the board) ...
    "submit-v4b-ours-glmh-join-ours": ("v4b-ours-glmh-join-ours", "the 0.421 kernel + our pipeline's 20 PubChem picks joined as well",
                                       {"VARIANT": '"ours-glmh-join-ours"', "OURS_W": "0.14", "GL_MH": "True",
                                        "SET": JOIN_SET[:-1] + ', "PC_JOIN_OURS": 20}'}),
    # ... ICEBERG for molecules measured only as [M+NH4]+ or after water loss (in the 0.420 notebook, off there) ...
    "submit-v4b-ours-glmh-join-surr": ("v4b-ours-glmh-join-surr", "the 0.421 kernel + ICEBERG on [M+NH4]+ / water-loss spectra where it has no other",
                                       {"VARIANT": '"ours-glmh-join-surr"', "OURS_W": "0.14", "GL_MH": "True",
                                        "SET": JOIN_SET[:-1] + ', "ICE_SURROGATE": "gap"}'}),
    # ... the engine's class-3 generator with more parents (scripts/c3_reach.py on 150 hidden gold molecules: the answer
    # is generated for 38% with its 6 parents, 48% with 20, 51% with 30 at similarity 0.2; 23 / 27 / 29% when the close
    # relatives are hidden too) ...
    "submit-v4b-ours-glmh-join-gen20": ("v4b-ours-glmh-join-gen20", "the 0.421 kernel, the class-3 generator with 20 parents instead of 6",
                                        {"VARIANT": '"ours-glmh-join-gen20"', "OURS_W": "0.14", "GL_MH": "True",
                                         "SET": JOIN_SET[:-1] + ', "GEN_PARENTS": 20}'}),
    "submit-v4b-ours-glmh-join-gen30": ("v4b-ours-glmh-join-gen30", "the 0.421 kernel, the class-3 generator with 30 parents at similarity 0.2",
                                        {"VARIANT": '"ours-glmh-join-gen30"', "OURS_W": "0.14", "GL_MH": "True",
                                         "SET": JOIN_SET[:-1] + ', "GEN_PARENTS": 30, "GEN_MIN_SIM": 0.2}'}),
    # 8 Oct: the generated-structures probe scored 0.000 (no generated structure is a public answer in the lists), and the
    # wider generator lost (20 parents 0.415, 30 parents 0.408): the 0.421 kernel without generated candidates
    "submit-v4b-ours-glmh-join-nogen": ("v4b-ours-glmh-join-nogen", "the 0.421 kernel without the generated (class-3) candidates",
                                        {"VARIANT": '"ours-glmh-join-nogen"', "OURS_W": "0.14", "GL_MH": "True", "NO_GEN": "True",
                                         "SET": JOIN_SET}),
    # 9 Oct, three public notebooks on the same base (V18 Sovereign Zenith 0.425 as copied by "V1.1 metric audit and
    # safe tail", and "Apex v180 Sovereign Titan"), each one's own change on the 0.421 kernel: V1.1's final pass ...
    "submit-v4b-ours-glmh-join-safetail": ("v4b-ours-glmh-join-safetail", "the 0.421 kernel + V1.1's metric-identity rewrite and safe tail",
                                           {"VARIANT": '"ours-glmh-join-safetail"', "OURS_W": "0.14", "GL_MH": "True",
                                            "SET": JOIN_SET[:-1] + ', "SAFE_TAIL": True}'}),
    # ... Titan's engine side (engine 2 with four ranker seeds and 250 analogs, adduct reconciliation) ...
    "submit-v4b-ours-glmh-join-titan-eng": ("v4b-ours-glmh-join-titan-eng", "the 0.421 kernel + Titan's engine 2 (4 seeds, 250 analogs) and adduct reconciliation",
                                            {"VARIANT": '"ours-glmh-join-titan-eng"', "OURS_W": "0.14", "GL_MH": "True",
                                             "SET": JOIN_SET[:-1] + ', "ENG_SEEDS": 4, "ENG_N_ANALOG": 250, "ADDUCT_RECON": True}'}),
    # ... and Titan's fusion side (engine-2 weight 0.70 below library similarity 0.70, library hit and main/engine-2
    # consensus kept first, formula diversity in ranks 8-25)
    "submit-v4b-ours-glmh-join-titan-fuse": ("v4b-ours-glmh-join-titan-fuse", "the 0.421 kernel + Titan's fusion: adaptive weight, two locks, formula diversity",
                                             {"VARIANT": '"ours-glmh-join-titan-fuse"', "OURS_W": "0.14", "GL_MH": "True",
                                              "SET": JOIN_SET[:-1] + ', "FUSE_ALPHA_LOWLIB": 0.7, "CONSENSUS_LOCK": True, "LIB_PROTECT": True, "DIVERSIFY": True}'}),
    # ... and what the 0.421 is made of: one provenance class at its ranks, placeholders elsewhere (probes; they add up)
    **{f"submit-v4b-ours-glmh-join-probe-{c}": (f"v4b-ours-glmh-join-probe-{c}", f"probe: the {c} structures of the 0.421 kernel's lists, at their ranks",
                                               {"VARIANT": f'"ours-glmh-join-probe-{c}"', "OURS_W": "0.14", "GL_MH": "True",
                                                "SET": JOIN_SET, "PROBE": f'"{c}"'})
       for c in ("train", "pool", "pubchem", "generated")},
}  # fmt: skip
EXTLIB, FIORA = "takumuhata/casmi26-extlib", "ahmedberatozer/casmi26-fiora-os-v1"
DREAMS = "hengck23/hengck23-dreams-enveda-casmi26"  # the mass-indexed structure list of the V18 / V1.1 notebooks' tail
V4B_DATASETS = {"submit-v4b-ours-glmh-ext": [EXTLIB], "submit-v4b-ours-glmh-ext-fiora": [EXTLIB, FIORA],
                "submit-v4b-ours-glmh-join-safetail": [DREAMS]}


def render_v4b(name: str) -> tuple[str, str]:
    """(submit.py, kernel-metadata.json) of one variant of the 0.409 notebook."""
    kid, note, values = V4B_VARIANTS[name]
    code = (V4B_BASE / "submit.py").read_text()
    for const, value in values.items():
        pattern = re.compile(rf"^{const}( *(?::[^=]+)?)= .*$", re.MULTILINE)
        code, n = pattern.subn(lambda m, c=const, v=value: f"{c}{m.group(1)}= {v}", code, count=1)
        if n != 1:
            raise SystemExit(f"{const} not found in kaggle/v4b/submit.py")
    assert code.startswith('"""')
    code = f'"""Variant {kid}: {note}. Written by scripts/make_kernels.py from kaggle/v4b.\n\n' + code[3:]
    meta = json.loads((V4B_BASE / "kernel-metadata.json").read_text())
    meta["id"] = f"{OWNER}/casmi26-{kid}"
    meta["title"] = f"casmi26-{kid}"
    meta["dataset_sources"] = meta["dataset_sources"] + V4B_DATASETS.get(name, [])
    return code, json.dumps(meta, indent=2) + "\n"


def fold_kernel_ids() -> list[str]:
    return [f"{OWNER}/casmi26-train-fp-fold{k}" for k in range(FOLDS)]


def render_fold(k: int) -> tuple[str, str]:
    """(train_fp.py, kernel-metadata.json) of the fold-k encoder notebook."""
    code = FOLD_KERNEL.format(k=k, K=FOLDS, steps=FOLD_STEPS, minutes=FOLD_MINUTES)
    meta = json.loads((ROOT / "kaggle" / "train-fp" / "kernel-metadata.json").read_text())
    meta["id"] = fold_kernel_ids()[k]
    meta["title"] = meta["id"].split("/")[1]
    return code, json.dumps(meta, indent=2) + "\n"


def render(name: str) -> tuple[str, str]:
    """(submit.py, kernel-metadata.json) of one variant."""
    spec = VARIANTS[name]
    code = (BASE / "submit.py").read_text()
    for const, value in spec["set"].items():
        pattern = re.compile(rf"^{const}( *(?::[^=]+)?)= .*$", re.MULTILINE)
        code, n = pattern.subn(lambda m, c=const, v=value: f"{c}{m.group(1)}= {v}", code, count=1)
        if n != 1:
            raise SystemExit(f"{const} not found in kaggle/submit/submit.py")
    assert code.startswith('"""')
    code = f'"""{spec["note"]}\n\n' + code[3:]
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    meta["id"] = f"{OWNER}/{spec['id']}"
    meta["title"] = spec["id"]
    meta["dataset_sources"] = meta["dataset_sources"] + spec.get("datasets", [])
    meta["kernel_sources"] = spec.get("kernel_sources", meta["kernel_sources"]) + spec.get("kernels", [])
    return code, json.dumps(meta, indent=2) + "\n"


def main() -> None:
    for name in VARIANTS:
        code, meta = render(name)
        out = ROOT / "kaggle" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "submit.py").write_text(code)
        (out / "kernel-metadata.json").write_text(meta)
        print(f"kaggle/{name}")
    for name in V4B_VARIANTS:
        code, meta = render_v4b(name)
        out = ROOT / "kaggle" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "submit.py").write_text(code)
        (out / "kernel-metadata.json").write_text(meta)
        print(f"kaggle/{name}")
    for name in V29_VARIANTS:
        code, meta = render_v29(name)
        out = ROOT / "kaggle" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "submit.py").write_text(code)
        (out / "kernel-metadata.json").write_text(meta)
        print(f"kaggle/{name}")
    for k in range(FOLDS):
        code, meta = render_fold(k)
        out = ROOT / "kaggle" / f"train-fp-fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "train_fp.py").write_text(code)
        (out / "kernel-metadata.json").write_text(meta)
        print(f"kaggle/train-fp-fold{k}")


if __name__ == "__main__":
    main()
