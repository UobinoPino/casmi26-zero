"""Convert ICEBERG / GLACIER weights between the forms the jobs need.
  python mspred_ckpt.py lightning IN OUT   {hyper_parameters, state_dict} (V16's runner form) -> a checkpoint
                                            LightningModule.load_from_checkpoint reads (predict_gen.py)
  python mspred_ckpt.py runner IN OUT      a Lightning checkpoint (best.ckpt) -> {hyper_parameters, state_dict}, the
                                            form V16's casmi26-iceberg / casmi26-glacier runners load
"""
import sys

import torch

mode, src, dst = sys.argv[1:4]
c = torch.load(src, map_location="cpu", weights_only=False)
if mode == "lightning":
    import pytorch_lightning as pl
    out = {"state_dict": c["state_dict"], "hyper_parameters": c.get("hyper_parameters", {}),
           "pytorch-lightning_version": pl.__version__, "epoch": 0, "global_step": 0}
elif mode == "runner":
    out = {"hyper_parameters": dict(c.get("hyper_parameters", {})), "state_dict": c["state_dict"]}
else:
    raise SystemExit(f"unknown mode {mode}")
torch.save(out, dst)
print(f"{mode}: {src} -> {dst} ({len(out['state_dict'])} tensors)")
