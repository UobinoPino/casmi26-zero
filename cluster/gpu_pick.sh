# Sourced by GPU jobs. The cluster's GPUs are shared: other users' processes can hold most of a GPU's
# memory while our job runs on it (a dg16 smoke run lost Engine 1 to "CUDA out of memory" with 20 of
# the L4's 22 GB taken by two foreign processes). pick_gpu NEED_GB chooses, among the GPUs this job
# can see, the one with the most free memory, waits (every 5 minutes, up to 2 hours) until it has
# NEED_GB free, and exports CUDA_VISIBLE_DEVICES to it alone. Run it right before the GPU work, after
# the notebook environment exists (bash cluster/kaggle_nb.sh with no run builds it): it uses its torch.
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
pick_gpu() {
  local need="${1:-12}" i dev free vis
  IFS=, read -r -a vis <<< "${CUDA_VISIBLE_DEVICES:-}"
  for i in $(seq 24); do
    read -r dev free < <("$CASMI_NODE/kenv/bin/python" -c '
import sys, torch
f = [(torch.cuda.mem_get_info(i)[0] / 2**30, i) for i in range(torch.cuda.device_count())]
for g, i in f:
    print(f"  GPU {i}: {g:.1f} GB free", file=sys.stderr, flush=True)
b = max(f) if f else (0.0, -1)
print(b[1], round(b[0], 1))')
    if [ "${dev:--1}" -ge 0 ] && awk "BEGIN{exit !($free >= $need)}"; then
      if [ ${#vis[@]} -gt 0 ] && [ -n "${vis[0]}" ]; then export CUDA_VISIBLE_DEVICES="${vis[$dev]}"; else export CUDA_VISIBLE_DEVICES="$dev"; fi
      echo "[$(date -Is)] using GPU $CUDA_VISIBLE_DEVICES ($free GB free)"
      return 0
    fi
    echo "[$(date -Is)] no GPU with $need GB free (best: $free GB): waiting 5 minutes"
    sleep 300
  done
  echo "no GPU with $need GB free after 2 hours" >&2
  return 1
}

# wait_gpu DEV NEED_GB: wait (every 5 minutes, up to 2 hours) until GPU DEV (an index among the GPUs this
# job sees) has NEED_GB free; for jobs that run one lane per GPU (cluster/engine1_check.sh)
wait_gpu() {
  local dev="$1" need="${2:-12}" i free
  need="${E1CHK_GPU_NEED:-$need}"          # E1CHK_GPU_NEED=0: do not wait at all
  if awk "BEGIN{exit !($need <= 0)}"; then return 0; fi
  for i in $(seq 24); do
    free="$("$CASMI_NODE/kenv/bin/python" -c "import torch; print(round(torch.cuda.mem_get_info($dev)[0] / 2**30, 1))" 2>/dev/null || echo 0)"
    if awk "BEGIN{exit !($free >= $need)}"; then echo "[$(date -Is)] GPU $dev: $free GB free"; return 0; fi
    echo "[$(date -Is)] GPU $dev: only $free GB free (need $need): waiting 5 minutes"
    sleep 300
  done
  echo "[$(date -Is)] GPU $dev: still under $need GB free after 2 hours: running anyway"
}
