# Sourced by every cluster job (and safe on the login node: it only sets variables and makes folders).
# Layout: code on /work (shared, small), the master copy of the data on /work (shared, ~50 GB quota),
# a fast copy of it on each node's own /scratch_local (NVMe on the GPU nodes, wiped after 30 days).
umask 077  # the data is CC BY-NC and /scratch_local is world-writable: our folders stay private
export CASMI_REPO="${CASMI_REPO:-/work/$USER/casmi26}"
export CASMI_MASTER="${CASMI_MASTER:-/work/$USER/casmi-data}"      # competition/ and datasets/<owner>/<slug>/
export CASMI_RESULTS="${CASMI_RESULTS:-/work/$USER/casmi-results}" # outputs that must survive the job
export CASMI_NODE="/scratch_local/$USER/casmi"                     # this node's fast copy and scratch
export UV_CACHE_DIR="/scratch_local/$USER/uv-cache"
export UV_PROJECT_ENVIRONMENT="$CASMI_NODE/venv"                   # one environment per node, built from uv.lock
export UV_FROZEN=1
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
mkdir -p "$CASMI_RESULTS" 2>/dev/null || true
# Temporary files on this node's scratch (the GPU nodes' / is 95% full: never /tmp). The login node
# has no /scratch_local: there TMPDIR stays as it was, so qsub can still write its own temp files.
# CASMI_TMPDIR: a run's own temp folder, when two runs share a node (cluster/engine1_check.sh).
if mkdir -p "${CASMI_TMPDIR:-$CASMI_NODE/tmp}" "$UV_CACHE_DIR" 2>/dev/null; then export TMPDIR="${CASMI_TMPDIR:-$CASMI_NODE/tmp}"; fi

# Copy what changed in the master data to this node (rsync: only new or modified files).
stage_data() {
  [ -d "$CASMI_MASTER" ] || { echo "no master data at $CASMI_MASTER: run cluster/fetch_data.sh first" >&2; return 1; }
  mkdir -p "$CASMI_NODE/data"
  if command -v rsync >/dev/null; then rsync -a "$CASMI_MASTER"/ "$CASMI_NODE/data/"; else cp -ru "$CASMI_MASTER"/. "$CASMI_NODE/data/"; fi
  # the repo's commands read --data data: point it at this node's copy of the competition files
  ln -sfn "$CASMI_NODE/data/competition" "$CASMI_REPO/data"
}

# Build (or update) this node's environment from uv.lock; fast after the first time (cache on the node).
node_env() { (cd "$CASMI_REPO" && uv sync --group dev --quiet); }
