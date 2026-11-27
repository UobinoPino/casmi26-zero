#!/usr/bin/env bash
# Shortcuts in the offline worlds (cluster/kp_leak.py), a few minutes on the login node:  bash cluster/kp_leak.sh
here="$(cd "$(dirname "$0")" && pwd)"; R0="${CASMI_RESULTS:-/work/$USER/casmi-results}"
cd "$here/.." && uv run python cluster/kp_leak.py --k "$R0/kp-v4" --queries "$R0/kp/queries.parquet"
