# K3 pipeline: state on 14 Nov 2026

Goal: generators -> features -> one XGBoost ranker, every model trained offline without the query molecules.
Control and current best: `casmi26-base0487` (board 0.487). Leader: 0.541 (as told by the user).

## Board facts (the 0.487 base)
- answered at rank 1: 0.448; at rank 2: 0.078; deeper: 0.004. Stage 1 alone (board 0.465): 0.433 / 0.039.
- generation beyond pools: m4a 0.003, m6b 0.001. Top-2 swap by ICEBERG/GLACIER: 0.487 / 0.483 / 0.480 / 0.432 / 0.393 at P >= 0.8 / 0.6 / 0.4 / 0.25 / 0.1.
- old probe, PubChem channel alone (V16): 0.060 -> PubChem-only class estimated at 14-19 % of the board (unverified).

## Built
- Split K3: `src/casmi26/k3.py`, `cluster/k3_build.sh` -> `$CASMI_RESULTS/splits-k3` (250 gold, 1000 silver, 3000 bronze; 4.9 % of
  structures never trained on; ranker folds by similarity group; sealed part = fold -1 in splitk_eval.csv).
  In its assignment every query and margin structure has fold -1, so any trainer's "full" model (--splitk-fold -1) is honest for all queries.
- Twin-free fingerprint model: `$CASMI_RESULTS/engine1-fp-k3/models/full-360m.pt` (seed 0). Query logits: `.../models/queries.npz/.csv`
  (`E1FP_PREDICT=0,1,2,3,4,-1 E1FP_PROTO=1 bash cluster/engine1_fp.sh` with CASMI_SPLITS and E1FP_TAG=-k3).
- `cluster/k3_recall.py` (recall of every list of a run), `cluster/k3_rank_proto.py` (learned merge of the stage lists).

## Measured offline
- Answer in a pool: listed 98-100 % of the time within 50 candidates. Recall is not the problem there.
- PubChem window retrieval by the twin-free fingerprint model alone (window capped at 1,500): first / top 25 / top 200 =
  gold 0.14 / 0.67 / 0.95, silver 0.33 / 0.84 / 0.97, bronze 0.21 / 0.65 / 0.92.
- Learned merge on the October V16 runs (gold + silver, four cases), ranks + fingerprint score, case weights 0.45 / 0.03 / 0.03 / 0.17:
  both pools gold -0.018, silver +0.002; PubChem-only silver 0.180 -> 0.300; weighted +0.026 (gold), +0.030 (silver).
- The 0.487 offline port (b0487chk runs) shows no PubChem answers for silver; unexplained. Use the V16 harness (dg16chk runs).

## Open
- No simulation of a natural-product-like PubChem-only molecule (gold and bronze stay in Engine 2's COCONUT copy).
- Kaggle inference path for the ranker (fingerprint model inference on test spectra + union + XGBoost) is not built.
- Base models still to retrain without the queries: scorer, per-spectrum fingerprint reading, two-tower, de novo.
