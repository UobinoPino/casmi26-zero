"""The two training configs of cluster/c3_enc.sh, written from MIST's own canopus config and the features on disk:
  scratch.yaml  MIST's architecture from random weights on our spectra
  ft.yaml       the same, started from the public checkpoint: its model block is copied from the checkpoint itself
                (the trainer refuses a start whose architecture differs by a single key)
Every shard is one training source; each gives its share of the step's batch, so a step sees all of the data's parts.
    python c3_enc_cfg.py --compact E/compact --base mist-src/configs/noaug/canopus.yaml --out E/cfg [--public ckpt]
"""
import argparse
import copy
import json
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--public", default="")
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--accumulation", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3.75e-4); ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, default=120000); ap.add_argument("--max-steps-ft", type=int, default=0)
    ap.add_argument("--every", type=int, default=0, help="validate and checkpoint every N steps (0: about a third of an epoch)")
    ap.add_argument("--precision", default="bf16"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    root = Path(a.compact).resolve()
    shards = sorted(p.parent.parent for p in root.glob("shard_*/train/manifest.json"))
    assert shards, f"no shard_*/train under {root}"
    rows = [json.loads((s / "train" / "manifest.json").read_text())["rows"] for s in shards]
    val = root / "shard_00" / "val"
    assert (val / "manifest.json").is_file(), f"no {val}"
    per = max(1, a.batch // len(shards))
    assert min(rows) >= per, f"a shard has {min(rows)} rows, fewer than its share of the batch ({per})"
    batch = per * len(shards)
    epoch = sum(rows) / (batch * a.accumulation)
    every = a.every or int(min(4000, max(200, round(epoch / 3, -2))))
    base = yaml.safe_load(Path(a.base).read_text())

    def make(name, lr, steps, model=None, warmup=None):
        c = copy.deepcopy(base)
        if model is not None:
            c["model"] = copy.deepcopy(model)
        c["experiment"].update(name=f"enveda_{name}", from_scratch=model is None, release_filename=f"mist_enveda_{name}.ckpt")
        c["data"] = dict(dataset_name="canopus_all",
                         training_sources=[dict(name=s.name, source_type="real", cache=str(s / "train"), batch_size=per, seed_offset=17 + i)
                                           for i, s in enumerate(shards)],
                         validation_source=dict(cache=str(val), batch_size=256), num_workers=a.workers, prefetch_factor=2)
        c["optimizer"].update(learning_rate=lr)
        if warmup is not None:
            c["optimizer"]["warmup_steps"] = warmup
        c["train"].update(max_steps=steps, lr_schedule_total_steps=steps, gradient_accumulation=a.accumulation, validate_every=every,
                          checkpoint_every=every, log_every=100, precision=a.precision, expected_world_size=1,
                          retain_validation_checkpoints=False, retain_endpoint_checkpoint=True, output_dir=f"runs/{name}")
        return c
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfgs = {"scratch": make("scratch", a.lr, a.max_steps)}
    if a.public:
        import torch
        ck = torch.load(a.public, map_location="cpu", weights_only=False)
        cfgs["ft"] = make("ft", a.lr_ft, a.max_steps_ft or a.max_steps // 2, model=ck["config"]["model"], warmup=500)
        n = sum(v.numel() for v in ck["ema_model"].values() if hasattr(v, "numel"))
        print(f"public checkpoint: step {ck.get('step')}, dataset {ck.get('data_provenance', {}).get('target_val', {}).get('dataset_name')}, "
              f"{n:,} values in the EMA state")
        init = Path(a.public).resolve()
        if ck.get("data_provenance", {}).get("target_val", {}).get("dataset_name") != "canopus_all":
            # the trainer starts only from a checkpoint that names the same dataset: the release names none, or another;
            # the weights are untouched, the copy only carries the name
            ck.setdefault("data_provenance", {}).setdefault("target_val", {})["dataset_name"] = "canopus_all"
            init = out / "ft_init.pt"
            torch.save(ck, init)
            print(f"the checkpoint names no canopus_all validation set: a copy with that name is the start ({init})")
        (out / "ft_init.txt").write_text(str(init))
        if ck["config"]["model"] != base["model"]:
            print("its model block differs from the base config's: scratch keeps the base's, ft uses the checkpoint's")
            cfgs["ft"]["train"].pop("expected_parameter_count", None); cfgs["ft"]["experiment"].pop("parameter_count", None)
    for name, c in cfgs.items():
        (out / f"{name}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(f"CFG {len(shards)} shards, {sum(rows):,} training records, batch {batch} ({per} per shard), one epoch = {epoch:,.0f} steps, "
          f"validation every {every}; " + "; ".join(f"{n}: {c['train']['max_steps']:,} steps at lr {c['optimizer']['learning_rate']}" for n, c in cfgs.items()))


if __name__ == "__main__":
    main()
