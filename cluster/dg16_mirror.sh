#!/usr/bin/env bash
# Superseded: the new base's data now lives on each GPU node's /scratch_local (cluster/dg16_env.sh,
# called by cluster/dg16_smoke.sh and later dg16 jobs), because /work's quota cannot hold it.
echo "use cluster/dg16_smoke.sh (its data is mirrored on the GPU node by cluster/dg16_env.sh)" >&2
exit 2
