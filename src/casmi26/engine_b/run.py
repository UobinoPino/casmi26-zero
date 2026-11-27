"""Run engine B on the test file and write its submission (default: the 0.88 two-ranker blend).

python -m casmi26.engine_b.run --out engine_b.csv [--limit 30] [--variant blend|pv|ours]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CALIBRATED = ("fp_merged_m1.pt", "fp_single_s2.pt")  # the two checkpoints its rank_train rows used


def select_fp_models(paths: list[str]) -> list[str]:
    calibrated = [p for p in paths if os.path.basename(p) in CALIBRATED]
    return calibrated or paths


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Engine B (public two-ranker engine)")
    parser.add_argument("--data", default=None, help="folder with train/test parquet")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", default="blend", choices=("blend", "pv", "ours"))
    parser.add_argument("--w-pv", type=float, default=0.88)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0, help="first N molecules only (smoke test)")
    parser.add_argument("--roots", default=None, help="where its datasets are (os.pathsep list)")
    args = parser.parse_args(argv)
    start = time.time()
    if args.roots:
        os.environ["CASMI_ENGINE_ROOTS"] = args.roots
    if args.data is None:
        from casmi26 import paths

        args.data = str(paths.data_dir())
    sys.path.insert(0, HERE)
    import casmi_engine as E  # found through the path above

    roots = E.ROOTS
    models = sorted({p for r in roots for p in glob.glob(os.path.join(r, "**", "fp_*.pt"),
                                                        recursive=True)})  # fmt: skip
    models = select_fp_models(models)
    print(f"engine B: fingerprint checkpoints {[os.path.basename(m) for m in models]}", flush=True)
    subs, _ = E.main(
        os.path.join(args.data, "test.parquet"),
        os.path.join(args.data, "train.parquet"),
        os.path.join(args.data, "sample_submission.csv"),
        E.find("sim_rank_rows_nofp.npz"),
        E.find("rank_train.npz"),
        models,
        workers=args.workers or os.cpu_count() or 1,
        limit=args.limit,
        w_pv=args.w_pv,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    subs[args.variant].to_csv(args.out, index=False)
    print(f"engine B: wrote {args.out} ({args.variant}, {len(subs[args.variant])} molecules, "
          f"{time.time() - start:.0f}s)", flush=True)  # fmt: skip
    return args.out


if __name__ == "__main__":
    main()
