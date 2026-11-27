"""Engine B: the public two-ranker engine (prvsiyan's analog-propagation pipeline with the
simulated-row ranker of megayak, as assembled in the public "two-ranker adduct-shifted" and "v36"
notebooks; Apache-2.0 Kaggle notebooks). pv.py, pv_fp.py, regio_generator.py and casmi_engine.py
are copied verbatim from those notebooks except where marked "casmi26:". Run it with
`python -m casmi26.engine_b.run`; the modules import each other as top-level names, so run.py puts
this folder on sys.path.

Inputs it looks for under CASMI_ENGINE_ROOTS (default /kaggle/input), all public Kaggle datasets:
prvsiyan/casmi26-fp-models-v2 (fp_merged_m1.pt, fp_single_s2.pt), prvsiyan/casmi26-ranker-features
(rank_train.npz), megayak/casmi26-simulated-ranker-rows (sim_rank_rows_nofp.npz) and
prvsiyan/coconut-casmi26-candidates (coco_fp.npy, coco_mass.npy, coco_meta.pkl, fp_bits.npy).
"""
