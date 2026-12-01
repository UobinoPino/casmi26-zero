#!/usr/bin/env bash
# The generator of lane 5 for Kaggle: the weights casmi26.zero.gen tuned on the whole panel (gen tune --holdout -1:
# zero/gen-RUN/final/gen.pt), with a note of what they are and of their size, as the private dataset
# <account>/casmi26-zero-gen. The kernel (kaggle/zero/zero.py, the lists gen and chain4g of scripts/ship_zero.sh) finds
# gen.pt there, checks its size against the note and says in its log which generator it read. The file that goes up
# holds what lane 5 reads and nothing else (the weights as tensors, the rest as plain values: no numpy object, which
# another numpy might not read back), and is read once here as the kernel reads it.
#   bash cluster/submit.sh --name zgpack --cpus 2 --mem 8 --hours 1 --no-stage -- bash cluster/zero_gen_pack.sh
# ZGEN_RUN=name: the generator zero/gen-name (g1 when left out). ZGEN_FILE=path: other weights than final/gen.pt of
# that run (weights that were not tuned on the whole panel are refused unless ZGEN_ANY=1: the kernel's log would then
# say NOT tuned, and scripts/ship_zero.sh refuses such a run). ZGEN_UPLOAD=0 stops before the upload.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZGEN_RUN:-g1}"
f="${ZGEN_FILE:-$CASMI_RESULTS/zero/gen-$run/final/gen.pt}"
K="$CASMI_NODE/zgen-pack"                                           # this node's scratch: the weights are on /work already
slug="casmi26-zero-gen"
echo "[$(date -Is)] zero_gen_pack on $(hostname): $f"
[ -s "$f" ] || { echo "ZGPACK FAILED: no $f (the generator tuned on the whole panel: casmi26.zero.gen tune --holdout -1 --out .../final)"; exit 2; }
zero_env || { echo "ZGPACK FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
mkdir -p "$K"
ZGEN_ANY="${ZGEN_ANY:-0}" "$ZPY" - "$K" "$run" "$f" <<'PY' || { echo "ZGPACK FAILED: the weights are not a generator this code can ship"; exit 1; }
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from casmi26.zero import gen

folder, run, source = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
path = folder / "gen.pt"
state = torch.load(source, map_location="cpu", weights_only=False)
tuned = state.get("tuned") or {}
whole = bool(tuned) and int(tuned.get("holdout", 0)) < 0
kind = state["cfg"]["kind"]
what = (f"{state.get('name') or run}, a {kind} of step {int(state.get('step', 0)):,}, "
        + (f"tuned {int(tuned.get('steps', 0)):,} steps on the encoder's own bits, " + ("the whole panel" if whole else f"fold {tuned.get('holdout')} held")
           if tuned else "NOT tuned on the encoder's own bits"))
if kind != "g":
    sys.exit(f"ZGPACK: {path} is a generator of kind {kind}: lane 5 on Kaggle is the beam search of a g")
if not whole and os.environ.get("ZGEN_ANY") != "1":
    sys.exit(f"ZGPACK: {what}: the weights for the test are the ones tuned on the whole panel (ZGEN_ANY=1 ships these all the same)")
lean = {"model": {k: v.detach().cpu() for k, v in state["model"].items()}, "cfg": dict(state["cfg"]), "tokens": [str(t) for t in state["tokens"]],
        "canvas": [float(x) for x in state["canvas"]], "step": int(state.get("step", 0)), "name": str(state.get("name") or run),
        "tuned": {k: int(v) for k, v in tuned.items()} if tuned else None}
torch.save(lean, path)
model, vocab, cfg, back = gen.load(path, torch.device("cpu"))       # as casmi26.zero.lane5 reads it
same = all(torch.equal(v, state["model"][k].cpu()) for k, v in model.state_dict().items())
if not same or len(vocab) != len(state["tokens"]) + len(gen.SPECIAL) or back["canvas"] != lean["canvas"]:
    sys.exit(f"ZGPACK: the file written for Kaggle does not read back as {source}")
md5 = hashlib.md5()
with open(path, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 22), b""):
        md5.update(block)
note = {"made": time.strftime("%Y-%m-%d %H:%M"), "what": what, "run": run, "bytes": path.stat().st_size, "md5": md5.hexdigest()[:12],
        "step": int(state.get("step", 0)), "tuned": tuned or None, "cfg": state["cfg"], "symbols": len(state["tokens"])}
(folder / "gen.json").write_text(json.dumps(note, indent=1) + "\n")
print(f"ZGPACK generator: {what} | {note['bytes'] / 1e6:.0f} MB, md5 {note['md5']}")
PY
ls -l "$K"
if [ "${ZGEN_UPLOAD:-1}" != 1 ]; then
  echo "ZGPACK ready in $K, not uploaded (ZGEN_UPLOAD=0)"
  echo "[$(date -Is)] zero_gen_pack done"; exit 0
fi
# the account: the one the wheel's dataset names (the laptop's scripts/ship_zero.sh reads the same file), else this node's own
owner="${KAGGLE_USERNAME:-$("$ZPY" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZGPACK FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the weights wait in $K"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$K/gen.pt" "$K/gen.json" > "$K/upload.log" 2>&1
rc=$?; tail -3 "$K/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$K/upload.log" || { tail -15 "$K/upload.log" | sed "s#$owner#ACCOUNT#g"; echo "ZGPACK FAILED: the upload of $slug (whole output in $K/upload.log); the weights wait in $K"; exit 1; }
echo "ZGPACK uploaded: $slug (ready)"
echo "ZGPACK done: on the laptop, bash scripts/ship_zero.sh --run NAME --list gen \"MESSAGE\" (the writings alone), or --list chain4g --at K --take N"
echo "[$(date -Is)] zero_gen_pack done"
