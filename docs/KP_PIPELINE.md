# KP: the one-ranker pipeline (15 Nov 2026)

Replaces the "learned merge of V16's lists" (board 0.379 against 0.464: a ranker trained on October fold-model
lists, with no molecule that has reference spectra in its training rows, does not transfer). KP reads no notebook
list: the same code makes the candidates and the features offline and on Kaggle.

## Steps (cluster/kp.py, cluster/kp_rank.py)
1. `queries`  query spectra of split K3 (250 gold, 1,000 silver, 3,000 bronze), up to 6 per molecule.
2. `stagea`   candidates by mass (10 ppm) from the pool (train structures + COCONUT) and the PubChem tier.
              Generators: every pool structure in the window (first 400 by fingerprint score), and the first 200
              PubChem structures by the fingerprint model and by each two-tower model. One row per metric key.
3. `library`  cosine on centroided 0.01 Da bins against every train spectrum that is not a query spectrum, at least
              4 matched peaks; same precursor: fragments only, another precursor: fragments + neutral losses.
              The candidate's own reference spectra (`lib_self`) and how much it resembles the 50 best hits (`ana*`).
              Margin molecules' spectra stay in the library.
4. `scorer`   the scorer kit's model (retrained without queries and margin: cluster/scorer_k3.py) on every candidate.
5. `kp_rank`  worlds, about 95 features, XGBoost learning-to-rank, tuned out of fold on the K3 group folds,
              each feature family removed in turn, the sealed fold read once.

## Worlds (only the answer's row changes)
- `pool`: answer in the pool, no reference spectra. `pc`: answer in PubChem only, listed only if a PubChem
  generator finds it. `c1`: answer has reference spectra in other libraries (only molecules that really do).
- Shares used for training weights and totals: pool 0.51, pc 0.17, c1 0.15. They are assumptions, not measurements.

## Jobs
- `cluster/kp_trial.sh` every step on 80 molecules (50 min the first time, 10 min after).
- `cluster/kp1.sh` GPU 0: scorer retrain. GPU 1: two-tower `tta2` (10 h, divergence guard), stage A, library, first ranker.
- `cluster/kp2.sh` scorer features, `tta2` scores as features, final ranker with ablation and the sealed check.

## Trial of 15 Nov (80 molecules, real files)
- PubChem window: median 5,417 structures, 90 % under 19,764. Stage A: 62 s for 80 molecules on 24 processes.
- Answer among a PubChem generator's first 200: bronze 0.76, gold 0.83, silver 0.95 (53 / 6 / 21 molecules).
- Scorer kit: 44 min of preparation before training starts.
- Fixed after it: the ranker uses xgboost's native interface (the scikit-learn wrapper failed once with an import
  error); the library similarity was inflated by uncentroided spectra (median best hit 1.000); the answer's
  hand-added drawing could stand for its key (a small advantage no decoy had).

## Not built yet
- Kaggle inference path (fingerprint logits from test spectra, then these same steps with `--no-truth`).
- All-rows refits of the fingerprint and two-tower models for Kaggle; ICEBERG / GLACIER as features;
  the PubChem popularity table and the natural-product tables as features.
- No simulation of a natural-product-like molecule that is in PubChem only (gold and bronze are in COCONUT).

## Version 4: the repair (cluster/kp6.sh, results in kp-v4)

Asked for: class-1 identification, pools and the PubChem shortlist as in the 0.492 notebook; the fingerprint models
stay. New module cluster/kp_c1.py (the same code offline and on Kaggle):

- **Library search** as the 0.492 second engine: prvsiyan's entropy similarity on cleaned spectra, 10 ppm on the
  neutral mass, plus the adduct-shifted match. Per candidate `ent_max`, `ent_mean`, `ent_shift`, `ent_n` (ranker
  features; zero for the answer in the pool and PubChem worlds). The kernels are copied from the notebook's `pv.py`
  and checked against it on random spectra.
- **External libraries, rank 1**: extlib, MassBank harmonised (without `is_casmi_subset`), the knowledge table's
  spectra (mass check passed). The APEX rule runs after the ranker (and after N-1c): the best match at sqrt-cosine
  >= TAU with >= K peaks goes first unless the library matched at >= LIB_TAU. TAU / K / LIB_TAU are chosen per version
  on out-of-fold lists (`apex-eval`; the 0.492's 0.80 / 4 / 0.90 is printed beside). Offline, an external record
  that is a query spectrum deposited again (cosine >= 0.98 at 0.001 m/z) is dropped. One difference from the
  notebook: a MassBank record's own precursor is used where its adduct is known (the notebook took exact mass + H).
- **Second pool**: COCONUT (prvsiyan) + ChEBI / LIPID MAPS + PubChemLite, all of the 10 ppm window (first 1000 by
  the fingerprint model); training structures in the window are always candidates. Not a feature of its own.
- **PubChem shortlist** as the 0.492 channel: the whole window scored on the ECFP4 block by the fingerprint model
  (first 5000), plus the 200 most documented (ln SIDs + ln PMIDs + 0.5 ln synonyms), then 300 per generator.
- **Popularity pinned**: stage A stops on a copy without the 11 count arrays (the /work copy had 5).
