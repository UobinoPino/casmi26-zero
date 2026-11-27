#!/usr/bin/env bash
# Step 1 of the DiffMS line: build the environment, fetch the public checkpoints, list what came.
#   bash cluster/submit.sh --name dmsetup --host gpu01 --gpus 1 --cpus 8 --mem 32 --hours 2 --no-stage -- bash cluster/diffms_setup.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/diffms_env.sh"
diffms_env
C="$DIFFMS_CKPT/diffms"
if [ ! -f "$C/.unpacked" ]; then tar -xzf "$C/diffms_checkpoints.tar.gz" -C "$C" && touch "$C/.unpacked"; fi
find "$C" -name "*.ckpt" -printf "%P  %s bytes\n" | sort
ls -la "$DIFFMS_CKPT"/mist
du -sh "$DIFFMS_CKPT"
