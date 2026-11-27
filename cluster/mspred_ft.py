"""Command line for fine-tuning an ms-pred model from saved weights, with the architecture those weights were built
with (run in the ms-pred checkout with its own python).

  python mspred_ft.py SCRIPT CONFIG.yaml INIT.pt [--dry] [key=value ...]

SCRIPT's options are read from its --help; values come from CONFIG.yaml's universal_args (ms-pred's own training
config of that model), then the weights' saved hyper_parameters (so the model matches them: the patched script
loads them strictly), then key=value overrides (dataset, split, save dir, learning rate, epochs...).
--init-checkpoint INIT.pt is added. Prints the command, then runs it (exit code passed on).
"""
import re
import subprocess
import sys

import torch
import yaml

argv = sys.argv[1:]
dry = "--dry" in argv
argv = [a for a in argv if a != "--dry"]
script, cfg, init, *kv = argv
py = sys.executable
help_text = subprocess.run([py, script, "--help"], capture_output=True, text=True).stdout
opts, flags = set(), set()
for line in help_text.splitlines():           # argparse help: "  --name METAVAR", "  --name {a,b}" or a bare "  --flag"
    for m in re.finditer(r"(?:^\s+|,\s*)--([a-z0-9][a-z0-9-]*)(\s+(?:[A-Z_][A-Z0-9_]*|\{[^}]*\}))?", line):
        opts.add(m.group(1))
        if not m.group(2):
            flags.add(m.group(1))
base = {k: v[0] if isinstance(v, list) else v for k, v in yaml.safe_load(open(cfg))["universal_args"].items()
        if not k.startswith("_")}
hp = torch.load(init, map_location="cpu", weights_only=False).get("hyper_parameters", {}) or {}
RUN_ONLY = {"gpu", "debug", "debug-overfit", "num-workers", "save-dir", "dataset-name", "dataset-labels", "split-name",
            "magma-folder", "magma-dag-folder", "test-checkpoint", "init-checkpoint", "version"}   # never from the weights
args, unused = dict(base), []
for k, v in hp.items():
    f = k.replace("_", "-")
    if f in opts and f not in RUN_ONLY and not isinstance(v, (list, dict, tuple)):
        args[f] = v
    else:
        unused.append(k)
for x in kv:
    k, v = x.split("=", 1)
    args[k] = v
args["init-checkpoint"] = init
cmd = [py, script]
for k, v in args.items():
    if k not in opts:
        print(f"  (not an option of {script}: {k}={v})")
        continue
    sv = str(v)
    if isinstance(v, bool) or sv.lower() in ("true", "false"):
        truth = v if isinstance(v, bool) else sv.lower() == "true"
        if k in flags:
            if truth:
                cmd.append(f"--{k}")
            continue
        sv = str(truth)
    if v is None or sv == "None":
        continue
    cmd += [f"--{k}", sv]
print("hyper_parameters not passed (not options, or lists):", unused)
print("COMMAND:", " ".join(cmd), flush=True)
if not dry:
    sys.exit(subprocess.run(cmd).returncode)
