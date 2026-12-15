# Reproducing the CASMI 2026 submission (pipeline `zero`, run `e6s3x`)

Submission: kernel `casmi26-z-chain5-e6s3x-mdp1x-progfriw5-hc6`, version 1
(public 0.481, private 0.410). Kernel source: `kaggle/zero/zero.py`.

This file says what each artefact the kernel loads is, where its inputs come from, and in which
order the scripts of this repository produce it. Every script documents its own options in its
first lines. Lines marked **TO FILL** hold values that are recorded in the cluster's logs and
result folders, not in the repository; section 7 gives the commands that print them.

## 1. What the kernel loads

| Kaggle dataset | Content | Made by |
| --- | --- | --- |
| `casmi26-code` | the `casmi26` wheel (this repository) | `scripts/build_code_dataset.py` |
| `casmi26-wheels` | `rdkit==2026.3.3` for Kaggle's Python | `scripts/download_wheels.py` |
| `casmi26-zero-e6s3x` | six encoders read as one, simulator S3, judge, rankers K/P/D, gate, promotion model, training spectra as a library, COCONUT, rehearsal lists | `cluster/zero_pack.sh`, `cluster/zero_promo.sh` |
| `casmi26-zero-db` | `pubchem_smiles.parquet` | `cluster/zero_db.sh` |
| `casmi26-zero-docs` | `docs.parquet` (PubChem deposit and article counts) | `cluster/zero_docs.sh` |
| `casmi26-zero-gen` | `gen.pt`, generator g6 | `cluster/zero_gen.sh`, `cluster/zero_gen_pack.sh` |
| `casmi26-zero-extlib` | public spectral libraries outside the training file | `cluster/zero_extlib.sh` |
| `casmi26-zero-glacier` | spectra GLACIER predicts for the known structures | `cluster/zero_pub.sh`, `cluster/zero_simup.sh` |
| `taeyangg4/casmi26-fr3to25-clean` | public third-party dataset (FRNet re-ranker), pinned by SHA-256 in `src/casmi26/zero/fr325.py` | its own `fr_train_clean_v1.py` |

Kaggle image: `kaggle/docker_image.txt`.

## 2. External data and licences

| Source | Used for | Licence | Where from |
| --- | --- | --- | --- |
| Competition `train.parquet`, `test.parquet` | every model, the library | competition rules | Kaggle |
| COCONUT (CSV export), 471,569 structures | known structures, decoys, simulated-spectra structures | CC0 | `cluster/zero_db.sh`; the table is `coconut.parquet` of the pack; download date **TO FILL** |
| PubChem `Compound/Extras` (`CID-SMILES`, `CID-InChI-Key`, `CID-SID`, `CID-PMID`, `CID-Synonym-filtered`, `CID-Patent`) | candidate table (112,144,668 structures), decoys, generator's structures, documentation counts | public domain | `ftp.ncbi.nlm.nih.gov`; the table used is the dataset `casmi26-zero-db`; download date **TO FILL** |
| ms-pred (Coley group), commit `e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6` | GLACIER inference code | MIT | https://github.com/coleygroup/ms-pred |
| GLACIER checkpoint trained on MassSpecGym (`best.ckpt`, 174 MB, sha256 `59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a`) | predicted spectra of the step `iso` | published by the authors; use confirmed by the competition host | link in ms-pred's README (`cluster/zero_pub_fetch.sh`) |
| MSnLib (`*_ms2.mgf.gz`, 20 files) | external library | CC BY 4.0 | Zenodo record 21105617 (v8), https://zenodo.org/records/21105617 |
| MassBank (`MassBank_RIKENformat.msp`) | external library | per record (CC BY, CC BY-NC-SA, …) | MassBank-data release, version **TO FILL** |
| Enveda-180 (`enveda-180-filtered.mgf.gz`) | external library | CC BY 4.0 | Zenodo record 21346580 (v3), https://zenodo.org/records/21346580 |
| MultiMS2 0.0.1 (zamboni-lab) | external library | data CC0-1.0 | Zenodo record 17417089, https://zenodo.org/records/17417089 |
| GNPS (`ALL_GNPS_NO_PROPOGATED.mgf`, downloaded 2026-12-09) | external library | per library, as GNPS lists them; sub-libraries kept: **TO FILL** | https://gnps.ucsd.edu/ProteoSAFe/libraries.jsp |
| FR 3-25 (`taeyangg4/casmi26-fr3to25-clean`, "CASMI26 FR 3-25 reranker (train-set weights)") | step `fr325` | none stated on the dataset page (**TO FILL** if the owner states one) | https://www.kaggle.com/datasets/taeyangg4/casmi26-fr3to25-clean |
| RDKit 2026.3.3 | chemistry, NP-likeness scorer | BSD-3 | PyPI |

FR 3-25 is not ours. Its dataset ships the weights (`fr_model.pt`, sha256 `4888123625bf…`, the hash
`src/casmi26/zero/fr325.py` pins), the training script `fr_train_clean_v1.py` (v1.0.0, seed 20261113, 12 epochs),
`train_provenance.json` with the sha256 of every input, and SOURCE.md. Its inputs: the competition's `train.parquet`;
negatives from free structure databases (COCONUT, LOTUS, PubChemLite, ChEBI, LIPID MAPS, NPAtlas, KNApSAcK, NPASS,
CMAUP, CMNPD); and a candidate-pool chemistry file. `structure_keys.parquet`, `structdb_v1/entries.parquet` and
`pool_chemistry.json` come without the code that made them, so its training can be read but not repeated bit for bit.
`fragfeat.py` and `model.py` are unchanged copies of the public notebook agentili/casmi26-fr-reranker-blend.

No NIST, Wiley or mzCloud data is used. `src/casmi26/zero/extlib.py` drops every record whose
library fields name one of them (including GNPS's NIST-derived libraries). No model of ours is
trained on the external libraries: their structures join the known structures and their spectra
give library evidence to candidates the training file never measured. The bank holds 22,289 spectra of 5,141
molecules the training file does not hold (spectra / molecules): Enveda-180 14,286 / 3,717, GNPS 2,191 / 938,
MassBank 4,771 / 379, MultiMS2 933 / 90, MSnLib 108 / 19. Left out as the training file's own: 2,759,946
spectra of 316,504 structures; left out as NIST, Wiley or mzCloud records: 6,073.

GNPS (`ALL_GNPS_NO_PROPOGATED.mgf`) is a collection of sub-libraries named in each record's ORGANISM field.
The 5,763 records of GNPS-NIST14-MATCHES are among the 6,073 left out. GNPS's library page states no licence
per sub-library. Sub-libraries that name a commercial source: SUMNER (Bruker MetaboBASE Plant Library, 904
records) and GNPS-SCIEX-LIBRARY (314 records); HMDB (2,235 records) is non-commercial. Which sub-libraries the
2,191 GNPS spectra of the bank come from, by `scripts/gnps_libs.py` (each bank row matched back to the GNPS
records with the same precursor m/z and polarity): 1,261 match one sub-library only, mostly
GNPS-ALKYLAMINES-LIBRARY (828), GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY (221), MSNLIB (131), GNPS-LIBRARY (25),
BIRMINGHAM-UHPLC-MS (22), BMDMS-NP (15); none of them is SUMNER, GNPS-SCIEX-LIBRARY or HMDB. The other 930 match
records of several sub-libraries, nearly always open ones (MassBank, MoNA, MSnLib, GNPS community library);
SUMNER appears only in such shared groups, next to MassBank and MoNA records of the same compound.

## 3. Hardware and environment

- Cluster: CPU nodes (28 cores) and one GPU node with 2 GPUs (**TO FILL**: GPU model). PBS queue through `cluster/submit.sh`.
- Layout: `cluster/env.sh` (`CASMI_REPO`, `CASMI_MASTER`, `CASMI_RESULTS`, node scratch).
- Python environments: `uv.lock` for the CPU code; `cluster/zero_env.sh` builds the torch environment (torch 2.10, Python 3.12, as on Kaggle).
- Rented GPUs: the generator through `cluster/zero_gen_export.sh` + `cloud/gen_cloud.sh`; encoder runs through `cluster/zero_modal_pack.sh` + `cloud/modal_enc.py`. **TO FILL**: which runs were trained where.

## 4. Order of the runs

Each line is launched from the cluster's login node unless it says otherwise. `--submit` queues
the job; `--after JOBID` chains it.

1. Data: `bash cluster/fetch_data.sh` (competition files), then `cluster/zero_db.sh` (COCONUT, PubChem table).
2. Split: `cluster/zero_prep.sh` (panel gold/silver/bronze, margin, ranker folds). Built once and never rebuilt.
3. Encoder `base`: `cluster/zero_enc.sh` (data cache, fold copy and all copy).
4. Judge data and judge: `cluster/zero_judge.sh --submit` (hard negatives from PubChem windows); the rich-code judge: `ZJUDGE_RUN=x1 ZJUDGE_RICH=1 bash cluster/zero_judge.sh --submit`.
5. Simulators: `cluster/zero_sim.sh`, then with `cluster/zero_duo.sh` the recipes `sim:s2` and `sim:s3` (`cluster/zero_recipes.sh`; S3 is a contrastive second phase from S2).
6. Other encoders, with `cluster/zero_duo.sh` / `cluster/zero_ab.sh` / `cluster/zero_all.sh`: `s1` (seed 1), `k128`, `e1b` (`--max-tokens 256 --pair 1`), `e2s` and `e2b` (one training query in four is a COCONUT natural product with spectra our simulator writes, `casmi26.zero.simspec`).
7. Encoders read as one, run `ens6`: `ZENS_RUNS="base s1 k128 e1b e2s e2b" ZENS_NAME=ens6 bash cluster/zero_ens.sh --submit` (the six names are the kernel's; **TO FILL**: confirm the command from the log).
8. Bench: `ZENC_RUN=ens6 bash cluster/zero_bench.sh --submit`.
9. Lane 4 for the table: `ZENC_RUN=ens6 ZLANE4_TABLE=1 bash cluster/zero_lane4.sh --submit`.
10. Generator g6: `cluster/zero_gen.sh --submit-data`; cross-fits of the encoder `cluster/zero_encx.sh` and `cluster/zero_encxw.sh` (conditions for training molecules the encoder never saw); training (`cluster/zero_gen.sh --submit`, or the rented GPU); `python -m casmi26.zero.gen tune --holdout -1` (1,500 steps); `ZGEN_RUN=g6 bash cluster/zero_gen_pack.sh`.
11. Phase 1 (evidence table, rankers): `cluster/zero_rank.sh --submit` with `ZRANK_SIMS` / `ZRANK_JUDGES` / `ZRANK_LANE5=g6`, then `ZENC_RUN=ens6 ZRANK_TAG=s3x1 bash cluster/zero_pick.sh s3@x1 e6s3x`: the run `e6s3x` is the choice `s3@x1` (simulator S3, judge x1) of the comparison `rank-ens6-s3x1`, picked 2026-12-07 (**TO FILL**: the `ZRANK_*` values of that comparison).
12. Gate: `ZENC_RUN=e6s3x bash cluster/zero_gate.sh --submit`.
13. Writings for the visible test: `python -m casmi26.zero.lane5 --test … --only` on a GPU (gives `zgen_writings.parquet`).
14. Pack: `ZENC_RUN=e6s3x ZPACK_GATE=columns:1 ZPACK_WRITINGS=…/zgen_writings.parquet bash cluster/zero_pack.sh --submit` (the kernel's log reports gate "columns", strength 1; **TO FILL**: confirm).
15. Documentation counts: `cluster/zero_docs.sh --submit`, `cluster/zero_docs2.sh`.
16. Promotion model: `ZENC_RUN=e6s3x ZPROMO_UPLOAD=1 bash cluster/zero_promo.sh --submit` (**TO FILL**: `ZPROMO_NP`, `ZPROMO_TAG` if used).
17. External libraries: downloads into `$CASMI_RESULTS/zero/extlib/raw` (by hand, section 2), then `bash cluster/zero_extlib.sh --submit`.
18. GLACIER store: `bash cluster/zero_pub.sh --fetch`, `bash cluster/zero_pub.sh --submit` ([M+H]+ at 20, 40, 60 eV, every known structure), then `ZSIMUP=glacier bash cluster/zero_simup.sh --submit`.
19. On the laptop, the kernel and the submission:

```bash
ZERO_FR_DATASET=OWNER/casmi26-fr3to25-clean bash scripts/ship_zero.sh --run e6s3x --list chain5 \
  --hold --conds 6 --mass 1 --docs 0.2 --np 1 --ext --after promo,iso,fr325 --iso glacier --iso-w 5 \
  --gen-hours 3 --fast --submit "chain5 e6s3x G6 + promo + iso glacier + fr325"
```

## 5. What the submitted run read (from the kernel's `zinfer.json` / `zgen.json`)

| Model | Steps | Seed |
| --- | --- | --- |
| Encoders `base`, `s1`, `k128`, `e1b`, `e2s`, `e2b` | all copy at step 64,198 | 0, 1, 0, 0, 0, 0 |
| Simulator S3 | 8,549 (second phase, from step 92,124 of S2) | 0 |
| Judge (rich codes) | 3,085 | 0 |
| Generator g6 | 119,793 + 1,500 tuning steps | 0 |
| LightGBM rankers, gate, promotion | – | 0, `deterministic` |

Settings of the kernel: list `chain5`, beam 256 held to the query's mass, 6 conditions, mass 1,
docs 0.2, NP-likeness 1, steps after the gate `promo,iso,fr325`, iso `glacier` weight 5, FR 3-25
weight 3 on places 3-25, 8 hours of which 3 for the generator.

## 6. Expected variability

- Training length is given in minutes and the learning rate follows them: on other hardware pass
  the step counts of section 5 (`--steps`) to train for the same work.
- GPU training uses TF32 and is not bit-for-bit deterministic; seeds are fixed.
- PubChem and COCONUT are downloaded at their current version; the tables used are the ones in
  `casmi26-zero-db` and in the pack.
- On Kaggle the kernel holds itself to 8 hours: on a slower machine the candidates' pieces are cut
  first (`ZINFER TIME SHORT` in the log).

## 7. Commands that print the values marked TO FILL (cluster)

```bash
R=/work/$USER/casmi-results
cat $R/zero/rank-e6s3x/pick.txt                      # the choice of simulators and judge
cat $R/zero/enc-*/recipe.txt 2>/dev/null             # what each encoder run trained
grep -h "ZENS" $R/logs/zens.*.log | tail -20         # the encoders read as one
grep -h "^ZPACK\|ZINFER gate" $(ls -t $R/logs/zpack.*.log | head -3)
grep -h "^ZPROMO" $(ls -t $R/logs/zpromo.*.log | head -1) | tail -20
grep -hE "^ZEXT" $(ls -t $R/logs/zext.*.log | head -1); ls -l $R/zero/extlib/raw
cat $R/zero/pub/pub.json; find $R/zero/pub/ckpt -name "*.ckpt" -exec sha256sum {} \;
ls -l --time-style=long-iso /work/$USER/casmi-data/zero-db /scratch_local/$USER/zero-db 2>/dev/null
nvidia-smi --query-gpu=name --format=csv,noheader
```
