#!/usr/bin/env bash
# Submit one command as a PBS job, with the data staged and the environment built on its node.
#   bash cluster/submit.sh [--gpus N] [--cpus N] [--hours H] [--mem GB] [--name NAME] [--host NODE] [--no-stage] [--after JOBID] [--wait] -- <command ...>
# --host: run on that node (e.g. gpu01, whose scratch holds the ms-pred data); default: wherever PBS places it.
# --mem: memory for the job in GB (default: the queue's).
# --after: start only once job JOBID has ended (however it ended), e.g. to queue a series of GPU jobs.
# --wait: stay until the job ends, then print its log (safe on the login node: it only polls qstat).
# CPU queue: up to 4 of your jobs at once, each <= 28 cores and <= 48 h. GPU queue: 1 job at a time,
# <= 2 L4 and <= 112 cores, <= 16 h. The job's log goes to $CASMI_RESULTS/logs/<name>.<time>.log.
# Runs nothing heavy itself: it writes a job script and calls qsub (allowed on the login node).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
# PBS's profile script reads unset variables: with set -u that would end this script silently
# (over a plain `ssh cluster '...'` nothing has sourced it yet, so qsub is not even on the PATH)
set +u; . /etc/profile.d/pbs.sh 2>/dev/null || true; set -u
gpus=0 cpus=8 hours=4 mem= name=casmi stage=1 wait=0 after= host=
while [ $# -gt 0 ]; do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --cpus) cpus="$2"; shift 2 ;;
    --hours) hours="$2"; shift 2 ;;
    --mem) mem="$2"; shift 2 ;;
    --name) name="$2"; shift 2 ;;
    --no-stage) stage=0; shift ;;
    --wait) wait=1; shift ;;
    --after) after="$2"; shift 2 ;;
    --host) host="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1 (the command goes after --)" >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] || { echo "no command after --" >&2; exit 2; }
if [ "$gpus" -gt 0 ]; then
  queue=gpu; [ "$gpus" -le 2 ] && [ "$cpus" -le 112 ] && [ "$hours" -le 16 ] || { echo "gpu queue: <= 2 GPUs, <= 112 cores, <= 16 h" >&2; exit 2; }
  select="select=1:ncpus=$cpus:ngpus=$gpus${mem:+:mem=${mem}gb}${host:+:host=$host}"
else
  queue=cpu; [ "$cpus" -le 28 ] && [ "$hours" -le 48 ] || { echo "cpu queue: <= 28 cores, <= 48 h" >&2; exit 2; }
  select="select=1:ncpus=$cpus${mem:+:mem=${mem}gb}${host:+:host=$host}"
fi
mkdir -p "$CASMI_RESULTS/logs" "$CASMI_RESULTS/jobs"
stamp="$(date +%Y%m%d-%H%M%S)"
job="$CASMI_RESULTS/jobs/$name.$stamp.pbs"
log="$CASMI_RESULTS/logs/$name.$stamp.log"
cmd="$(printf '%q ' "$@")"
cat > "$job" <<JOB
#!/bin/bash
#PBS -N ${name:0:15}
#PBS -q $queue
#PBS -l $select
#PBS -l walltime=$hours:00:00
#PBS -j oe
${after:+#PBS -W depend=afterany:$after}
#PBS -o $log.pbs
# PBS's own copy of the output (-o) is not delivered on this cluster: the job writes its log itself
# to /work, which every node shares.
exec > "$log" 2>&1
trap 'rc=\$?; echo "[\$(date -Is)] exit \$rc"' EXIT
set -euo pipefail
source "$CASMI_REPO/cluster/env.sh"
export OMP_NUM_THREADS=$cpus CASMI_CPUS=$cpus CASMI_JOB=$name
echo "[\$(date -Is)] \$(hostname) job \$PBS_JOBID: $cpus cores, $gpus GPU, $hours h"
cd "$CASMI_REPO"
$( [ "$stage" = 1 ] && echo stage_data || true )
node_env
echo "[\$(date -Is)] start: $cmd"
$cmd
echo "[\$(date -Is)] done"
JOB
id="$(qsub "$job")"
echo "job $id, log: $log (written as the job runs; follow with: tail -f on it)"
if [ "$wait" = 1 ]; then
  # this PBS keeps no job history: the job is over when qstat no longer knows it
  while qstat "$id" >/dev/null 2>&1; do sleep 20; done
  cat "$log" 2>/dev/null || echo "no log at $log: the job ended before its first line (see qsub's mail or ~/*.o*)"
fi
