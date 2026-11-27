"""The scorer kit (sanpier casmi_spectrum_model_v1, Apache-2.0) retrained on split K3: its own recipe as in
experiments/kaggle/nb/scorer-train-v80 (config verbatim, epochs 80), on train.parquet WITHOUT the query molecules
and their margin (fold -1 of splitk_assignment.parquet). Output: final_model.pt, config.json, model.py, features.py.
    python cluster/scorer_k3.py --kit DIR --train train.parquet --assignment splitk_assignment.parquet --work DIR --out DIR
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kit", required=True, help="folder with the kit's train.py, prepare.py, model.py, features.py, config.json")
ap.add_argument("--train", required=True); ap.add_argument("--assignment", default="", help="empty: every row (the model for Kaggle)")
ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--holdout-hours", type=float, default=5.0)
ap.add_argument("--refit-hours", type=float, default=6.0)
a = ap.parse_args()
T0 = time.time()
log = lambda *x: print(f"[scorer {time.strftime('%H:%M:%S')}]", *x, flush=True)
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

log("torch", torch.__version__, "| cuda", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
work, out, kit = Path(a.work), Path(a.out), Path(a.kit)
work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
train = Path(a.train)
if a.assignment:                                     # the training file without the queries and their margin
    asg = pd.read_parquet(a.assignment, columns=["inchikey14", "fold"])
    held = set(asg.inchikey14[asg.fold == -1].astype(str))
    train = work / "train_k3.parquet"
    pf = pq.ParquetFile(a.train)
    wr = pq.ParquetWriter(train, pf.schema_arrow)
    kept = dropped = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g)
        keep = ~np.isin(np.array(t.column("inchikey14").to_pylist(), dtype=object).astype(str), list(held))
        wr.write_table(t.filter(pa.array(keep)))
        kept += int(keep.sum()); dropped += int((~keep).sum())
    wr.close()
    log(f"TRAIN FILE without {len(held)} held structures: {kept} spectra kept, {dropped} dropped -> {train}")
stage = work / "kit_staged"
shutil.copytree(kit, stage, dirs_exist_ok=True)
prep = stage / "prepare.py"
src = prep.read_text()
OLD, NEW = "'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']"
if OLD in src:
    prep.write_text(src.replace(OLD, NEW)); log("kit: normalized_smiles alias added")
sys.path.insert(0, str(stage))
import prepare  # noqa: E402
import train as kit_train  # noqa: E402

cfg = json.loads((kit / "config.json").read_text())
cfg.update(train_path=str(train), work=str(work / "cache"), output=str(out), epochs=a.epochs,
           holdout_hours=a.holdout_hours, refit_hours=a.refit_hours, external_paths=[])
log("CFG", json.dumps({k: cfg.get(k) for k in ("seed", "epochs", "batch_size", "steps_per_epoch", "patience", "holdout_hours",
                                               "refit_hours", "width", "layers", "heads")}))
prepare.prepare(cfg)
log("PREP_DONE", round(time.time() - T0), "s")
result = kit_train.run(cfg)
log("TRAIN_RESULT", json.dumps(result, default=str)[:2000])
(out / "training_result.json").write_text(json.dumps(result, indent=2, default=str))
(out / "config_used.json").write_text(json.dumps(cfg, indent=2))
for name in ("model.py", "features.py", "config.json"):
    shutil.copy2(kit / name, out / name)
for p in sorted(out.iterdir()):
    if p.is_file():
        log("ARTIFACT", p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
assert (out / "final_model.pt").is_file(), "the kit wrote no final_model.pt"
log(f"SCORER_K3_DONE {round(time.time() - T0)} s")
