# casmi26-zero

The pipeline behind our final submission to the
[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) Kaggle
competition: up to 25 ranked structures (SMILES) for every molecule of the test, from its timsTOF MS/MS spectra.

| Submission | Public score | Private score | Private leaderboard |
| --- | --- | --- | --- |
| `casmi26-z-chain5-e6s3x-mdp1x-progfriw5-hc6`, version 1 | 0.481 | 0.410 | 67th |

**To reproduce it, read [docs/REPRODUCE_ZERO.md](docs/REPRODUCE_ZERO.md)**: every artefact the kernel loads, the data
and licence behind each one, the order of the runs, the steps and seeds of every model, and the expected variability.

The pipeline was rebuilt from zero on 27 November 2026 (`src/casmi26/zero`): every model in it is trained by us on the
competition's training file and on open data, except two public re-rankers used as they are published (GLACIER and
FR 3-25, see below). The first commit of this repository is a snapshot of the code before
that date, which the pipeline still imports (`casmi26.paths`, `casmi26.spectra`, `casmi26.chem`, ...); the earlier
pipelines and their README are kept for reference in [docs/README_LEGACY.md](docs/README_LEGACY.md).

## How the final pipeline works

For every query molecule the kernel (`kaggle/zero/zero.py`, which calls `casmi26.zero.infer`) builds three sets of
candidates, ranks each with a learned ranker, merges them with a learned gate, then re-orders the finished list with
evidence no ranker reads.

```
query spectra ──► encoder ensemble (6 encoders) ──► fingerprint + embedding
                                                     │
          ┌──────────────────────────────────────────┼───────────────────────────────────────┐
          ▼                                          ▼                                       ▼
  K  known structures                        P  PubChem                             D  new structures
  training file, COCONUT,                    112 M structures                       lane 4: derivatives of the nearest known
  external libraries                         in the query's mass window             lane 5: generator G6 writes structures
          │                                          │                                 from the encoder's bits (GPU)
          ▼                                          ▼                                       ▼
  evidence table: encoder scores, library similarity (lane 1), fragments, judge X1, simulator S3, mass error, ...
          │                                          │                                       │
          ▼                                          ▼                                       ▼
     ranker K (LightGBM)                        ranker P                                ranker D
          └──────────────────────────────► gate (reads each set's columns) ◄─────────────────┘
                                                     │
                            evidence weighed in: mass error, PubChem documentation, NP-likeness
                                                     │
                            after the gate: promo ─► iso (GLACIER) ─► fr325 (FR 3-25)
                                                     │
                                              25 structures per molecule
```

| Stage | What it does | Code | Trained by |
| --- | --- | --- | --- |
| Encoder ensemble | Six transformers (`base`, `s1`, `k128`, `e1b`, `e2s`, `e2b`) map a molecule's spectra to a fingerprint and an embedding; their scores are averaged | `encoder`, `ensemble`, `encdata`, `hard`, `simspec` | `cluster/zero_enc.sh`, `zero_duo.sh`, `zero_all.sh`, `zero_ens.sh` |
| Lane 1, library | Similarity of the query to reference spectra: the training file and the external libraries | `libev`, `extlib` | `cluster/zero_extlib.sh` |
| Lanes 2-3, databases | Known structures and PubChem, in the query's mass window, ordered by the encoder | `lanes`, `sources` | `cluster/zero_db.sh` |
| Lane 4, derivatives | One or two rule-based edits of the known structures nearest to the query | `derive`, `lane4` | `cluster/zero_lane4.sh` |
| Lane 5, generator | G6 writes structures from the encoder's bits, its beam held to the query's mass, from 6 conditions | `gen`, `lane5`, `massbeam` | `cluster/zero_gen.sh`, `zero_encx.sh`, `zero_encxw.sh`, `zero_gen_pack.sh` |
| Fragments, judge, simulator | How well a candidate's pieces explain the peaks: fixed fragment features, the judge X1 (rich codes), the simulator S3 | `frag`, `judge`, `xrich`, `sim` | `cluster/zero_judge.sh`, `zero_sim.sh`, `zero_duo.sh` |
| Evidence table and rankers | One row per candidate; LightGBM rankers K, P, D trained out of fold on the bench | `table`, `rank` | `cluster/zero_bench.sh`, `zero_rank.sh`, `zero_pick.sh` |
| Gate | How likely each set is to hold the answer, read from what the set looks like | `gate` | `cluster/zero_gate.sh` |
| Evidence no ranker reads | Mass error (weight 1), PubChem deposits and articles (0.2), NP-likeness (1) | `evid`, `docs`, `nplike` | `cluster/zero_docs.sh` |
| Step `promo` | Learned promotion of a PubChem candidate over the first known structure | `promo` | `cluster/zero_promo.sh` |
| Step `iso` | Isomers of the first candidate, places 2-25, re-ordered by similarity to GLACIER's predicted spectra (weight 5) | `isosim`, `pub`, `pubsim` | `cluster/zero_pub.sh`, `zero_simup.sh` |
| Step `fr325` | Places 3-25 re-ordered by the public FRNet fragment re-ranker (weight 3) | `fr325` | public dataset, not trained here |

The settings of the submitted kernel are at its top: `LIST = "chain5"`, `PACK = "casmi26-zero-e6s3x"`,
`AFTER = "promo,iso,fr325"`, `ISO = "glacier"`, `ISO_W = 5`, `MASS = 1`, `DOCS = "0.2"`, `NP = "1"`, `EXT = True`,
`HOLD = True`, `CONDS = 6`, `GEN_HOURS = 3`. The kernel runs without internet in at most 8 hours, on a GPU for lane 5.

## External data

Only open data is used; no NIST, Wiley or mzCloud spectrum, and no model trained on them.

| Source | Used for | Licence |
| --- | --- | --- |
| Competition training file | every model | competition rules |
| COCONUT | known structures, decoys | CC0 |
| PubChem | candidates, decoys, documentation counts | public domain |
| MassBank, MSnLib, Enveda-180, MultiMS2, GNPS (NIST-derived records left out) | external spectral library | per library, CC0 / CC BY / CC BY-NC |
| GLACIER (ms-pred, checkpoint trained on MassSpecGym) | step `iso` | code MIT; use confirmed by the competition host |
| FR 3-25 (`taeyangg4/casmi26-fr3to25-clean`) | step `fr325` | public Kaggle dataset |
| RDKit 2026.3.3 | chemistry, NP-likeness | BSD-3 |

Details, versions and hashes: [docs/REPRODUCE_ZERO.md](docs/REPRODUCE_ZERO.md).

## Repository layout

```
src/casmi26/zero/      the pipeline (one module per stage; each module's docstring says what it does and how to run it)
src/casmi26/           shared code from before the pipeline: paths, spectra, chemistry, metric, databases
kaggle/zero/zero.py    the submission kernel
scripts/ship_zero.sh   builds the wheel, pushes the kernel to Kaggle, checks its log, submits
cluster/zero_*.sh      the jobs that build every artefact on a PBS cluster (each script's first lines say what it
                       needs, what it gives and how to launch it)
cloud/                 the same trainings on a rented GPU (generator) or on Modal (encoder)
tests/test_zero*.py    unit tests of the pipeline
docs/REPRODUCE_ZERO.md the reproduction guide
```

## Quick start

```bash
uv sync
uv run pytest -q tests/test_zero*.py
```

The tests that need torch or LightGBM skip themselves when those are missing (`uv add --group train torch lightgbm`
installs them).

The cluster jobs read `cluster/env.sh` (folders on the cluster) and `cluster/zero_env.sh` (the torch environment,
matched to Kaggle's Python and torch). The kernel is shipped from the laptop with `scripts/ship_zero.sh`; the command
of the final submission is in [docs/REPRODUCE_ZERO.md](docs/REPRODUCE_ZERO.md#4-order-of-the-runs).
