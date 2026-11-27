#!/usr/bin/env bash
# Plan step 4b, the slow part: a library of simulated [M+H]+ spectra from the pipeline's own GLACIER
# (cluster/gl_sim.py), one process per L4. First the structures that have measured spectra (every enveda-np-examples
# structure, 3000 of enveda-180: simulated against measured = how faithful the simulator is, step 4a), then COCONUT in
# a fixed random order, as far as the time allows. Each structure at CE 20, 40, 60 and their merge.
# The first minutes are a self-check on three known molecules. If it fails, nothing is simulated and the job runs the
# isomer gate on the gold structures instead (cluster/isomer_gate.sh, tested), so the GPU hours are not lost; the log
# then holds what is needed to fix the driver.
#   bash cluster/submit.sh --name glsim --host gpu01 --gpus 2 --cpus 32 --mem 120 --hours 8 --no-stage -- bash cluster/gl_sim.sh
#   SIM_HOURS=6.3 simulation time, from the job's start | SIM_MAX=400000 structures listed | SIM_CE=20,40,60
#   SIM_TAG=v1 the library's folder | SIM_FALLBACK=0: no isomer gate after a failed self-check
# The rest of COCONUT, next to library v1 (SIM_SKIP_TAG: the structures of that library are left out of the new list):
#   bash cluster/submit.sh --name glsim2 --host gpu01 --gpus 2 --cpus 32 --mem 120 --hours 2 --no-stage -- \
#     env SIM_TAG=v1b SIM_SKIP_TAG=v1 SIM_MAX=2000000 SIM_HOURS=1.5 SIM_FALLBACK=0 bash cluster/gl_sim.sh
# The job can be queued again as it is: chunks already written are kept, the list is not rebuilt.
# Library (a few GB: on the node, /work's quota is small): /scratch_local/$USER/glsim/<tag>/chunk_*.npz on gpu01
# List and logs, readable from the login node: $CASMI_RESULTS/glsim/<tag>/structs.tsv, logs/shard<g>.log
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
T0="$(date +%s)"
END="$(awk -v t="$T0" -v h="${SIM_HOURS:-6.3}" 'BEGIN{printf "%d", t + h * 3600}')"
log() { echo "[$(date -Is)] $*"; }
fallback() {
  log "NOT SIMULATED: $1"
  [ "${SIM_FALLBACK:-1}" = 1 ] || exit 3
  log "instead: the isomer gate on the gold structures (cluster/isomer_gate.sh)"
  GATE_LIBS=enveda-np-examples GATE_SUFFIX=_np bash "$here/isomer_gate.sh"
  log "isomer gate ended with $?; the simulation itself did not run (see above)"
  exit 3
}
dg16_master > /dev/null || fallback "V16's data is not on this node (dg16_master failed)"
bash cluster/kaggle_nb.sh > /dev/null || fallback "the notebook's environment could not be built"
kenv="$CASMI_NODE/kenv"
B="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
ICE="$(dirname "$(find "$B" -name ice_runner.py 2>/dev/null | head -1)")"; GL="$(dirname "$(find "$B" -name gl_runner.py 2>/dev/null | head -1)")"
[ -f "$GL/gl_runner.py" ] && [ -d "$ICE/wheels" ] || fallback "gl_runner.py or ICEBERG's wheels not found under $B"
O="$CASMI_RESULTS/glsim/${SIM_TAG:-v1}"; L="/scratch_local/$USER/glsim/${SIM_TAG:-v1}"; mkdir -p "$O/logs" "$L"
S="$O/structs.tsv"
P="${CASMI_CPUS:-16}"
if [ ! -s "$S" ]; then
  X="/work/$USER/casmi-data/external"
  co=""; for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv; do [ -e "$f" ] && { co="$f"; break; }; done
  pool="$(find "$B" -name pool_meta.parquet 2>/dev/null | head -1)"
  log "the list of structures (COCONUT file: ${co:-none}; pool: ${pool:-none})"
  uv run python "$here/gl_sim.py" list --train "/work/$USER/casmi-data/competition/train.parquet" \
    ${co:+--coconut "$co"} ${pool:+--pool "$pool"} --out "$S" --max "${SIM_MAX:-400000}" --procs "$((P > 4 ? P - 2 : 2))" \
    ${SIM_SKIP_TAG:+--skip "$CASMI_RESULTS/glsim/$SIM_SKIP_TAG/structs.tsv"} \
    || fallback "the list of structures could not be built"
fi
cat "$S.json" 2>/dev/null; echo
ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"; [ "$ngpu" -ge 1 ] || ngpu=1; [ "$ngpu" -le 2 ] || ngpu=2
T="$((P / ngpu > 1 ? P / ngpu : 1))"
shard() {            # shard GPU: one process on that GPU; started again when it stops to free its memory (exit 5)
  local g="$1" rc=0 n=0 rem
  while :; do
    rem="$(awk -v e="$END" -v n="$(date +%s)" 'BEGIN{printf "%.3f", (e - n) / 3600}')"
    awk "BEGIN{exit !($rem > 0.05)}" || break
    CUDA_VISIBLE_DEVICES="$g" OMP_NUM_THREADS="$T" MKL_NUM_THREADS="$T" "$kenv/bin/python" "$here/gl_sim.py" run "$GL" "$S" "$L" \
      --site "$CASMI_NODE/gate_site" --wheels "$ICE/wheels" --ce "${SIM_CE:-20,40,60}" --hours "$rem" --shard "$g/$ngpu" \
      --chunk "${SIM_CHUNK:-500}" --max-rss-gb "${SIM_RSS_GB:-40}" --max-gb "${SIM_MAX_GB:-30}" >> "$O/logs/shard$g.log" 2>&1
    rc=$?
    [ "$rc" = 5 ] && [ "$n" -lt 40 ] || break
    n=$((n + 1))
  done
  return "$rc"
}
rm -f "$L"/selfcheck_ok.*
for g in $(seq 0 $((ngpu - 1))); do echo "==== job ${PBS_JOBID:-local} $(date -Is)" >> "$O/logs/shard$g.log"; done
log "simulating on $ngpu GPU(s) until $(date -d "@$END" +%H:%M); first the self-check on GPU 0"
shard 0 & p0=$!
while kill -0 "$p0" 2>/dev/null && [ ! -f "$L/selfcheck_ok.0" ]; do sleep 10; done
if [ ! -f "$L/selfcheck_ok.0" ]; then
  wait "$p0"; rc=$?
  tail -n 150 "$O/logs/shard0.log"
  fallback "the self-check did not pass (exit $rc; the lines above are the end of $O/logs/shard0.log)"
fi
grep -h "self-check\|SELFCHECK\|model loaded\|CE buckets" "$O/logs/shard0.log" | tail -n 8
pids=("$p0")
for g in $(seq 1 $((ngpu - 1))); do shard "$g" & pids+=($!); done
while :; do
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" = 1 ] || break
  sleep 60; k=$((${k:-0} + 1))
  if [ $((k % 10)) = 0 ]; then
    for g in $(seq 0 $((ngpu - 1))); do log "$(grep "chunk\|END" "$O/logs/shard$g.log" | tail -n 1 | cut -c1-240)"; done
  fi
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=$?; done
for g in $(seq 0 $((ngpu - 1))); do log "$(grep "END" "$O/logs/shard$g.log" | tail -n 1 | cut -c1-240)"; done
"$kenv/bin/python" "$here/gl_sim.py" report "$L"
log "gl_sim done (exit $rc): library $L on $(hostname), logs $O/logs"
exit "$rc"
