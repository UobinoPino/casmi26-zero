#!/usr/bin/env bash
# The judge X3 (src/casmi26/zero/judge3.py): the judge X1's rich codes, the formula of the piece that explains every
# peak (src/casmi26/zero/xform.py), and a body that starts from the encoder E's weights. Two jobs:
#   form   on the CPU queue, 28 cores, on the node of the bench (its cache of the spectra), after X1's data:
#          1 a rehearsal: the bits of 300 molecules, then both copies of X3 for half a minute on the CPU, started
#            from E: a mistake that would show at night shows now
#          2 the sixteen bits of every (candidate, peak) of X1's data ($CASMI_RESULTS/zero/judge-x1/xdata), next to
#            them in zero/judge-x3/form (about an hour, as many GB as X1's codes)
#   train  on a GPU of gpu01, after the form job and after G (the zgen job in the queue), about two hours:
#          x3   the fold copy for ZJ3_MINUTES (30), started from E's fold copy, kept at the step that ranks X's 2,000
#               margin molecules best; the all copy, started from E's all copy, for as many steps: the model for Kaggle
#          x3s  the same bits with X's body (4 layers, 256 wide) from nothing, fold copy only, 12 minutes: what the
#               formula is worth without E
#          x3e  E's start without the formula (its bits all at 0), fold copy only, ZJ3_MINUTES: what E is worth
#               alone
#          then one line per judge, X (base), X1, X3, X3s, X3e, on the same margin molecules (ZJUDGE3 compare)
# From the login node, in a few seconds (it only queues):
#   bash cluster/zero_judge3.sh --submit
# ZJ3_ENC=ens6 the encoder run E is read from (enc_fold.pt, enc_all.pt; ZJ3_MEMBER=0 the member of an ensemble),
# ZJ3_DATA=x1 the judge whose data are read, ZJ3_RUN=x3 the name (zero/judge-x3, -x3s, -x3e), ZJ3_MINUTES=30,
# ZJ3_ABLATE=0 trains x3 alone, ZJ3_AFTER=JOBID the GPU job waits for that job instead of zgen (none: ZJ3_AFTER=none).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
run="${ZJ3_RUN:-x3}"; enc="${ZJ3_ENC:-ens6}"; data_of="${ZJ3_DATA:-x1}"; member="${ZJ3_MEMBER:-0}"
Z="$CASMI_RESULTS/zero"; J="$Z/judge-$run"; X="$Z/judge-$data_of/xdata"; E="$Z/enc-$enc"; FM="$J/form"; M="$Z/judge/mine"; F="$Z/folds"

if [ "${1:-}" = "--submit" ]; then
  for v in "$run" "$enc" "$data_of"; do [[ "$v" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJ3 FAILED: '$v' is not a name (ZJ3_RUN, ZJ3_ENC, ZJ3_DATA: letters, digits, _)"; exit 2; }; done
  [[ "$member" =~ ^[0-9]+$ ]] || { echo "ZJ3 FAILED: ZJ3_MEMBER is a number, not '$member'"; exit 2; }
  [ "$run" != "$data_of" ] || { echo "ZJ3 FAILED: ZJ3_RUN=$run would write next to the data it reads: another name"; exit 2; }
  { [ -s "$E/enc_fold.pt" ] && [ -s "$E/enc_all.pt" ]; } || { echo "ZJ3 FAILED: the encoder $enc is not whole in $E (enc_fold.pt, enc_all.pt)"; exit 2; }
  [ -s "$M/neg.parquet" ] || { echo "ZJ3 FAILED: no negatives in $M (cluster/zero_judge.sh mines them)"; exit 2; }
  dq=""
  if [ -s "$X/x_meta.json" ]; then
    grep -q '"rich": 1' "$X/x_meta.json" || { echo "ZJ3 FAILED: the data of $data_of in $X hold the codes of two bits: X3 reads rich codes"; exit 2; }
    echo "ZJ3 the data of $data_of are whole: $X"
  else
    dq="$(qstat -u "$USER" 2>/dev/null | awk '$4=="zjdata"{sub(/\..*/,"",$1); print $1}' | tail -1)"
    [ -n "$dq" ] || { echo "ZJ3 FAILED: no data of the judge $data_of in $X and no zjdata job in the queue (ZJUDGE_RUN=$data_of ZJUDGE_RICH=1 bash cluster/zero_judge.sh --submit builds them)"; exit 2; }
    echo "ZJ3 the data of $data_of are being built by the job $dq: the form job waits for it"
  fi
  case "${ZJ3_AFTER:-}" in
    none) gq="" ;;
    "") gq="$(qstat -u "$USER" 2>/dev/null | awk '$4=="zgen"{sub(/\..*/,"",$1); print $1}' | tail -1)"
        [ -n "$gq" ] && echo "ZJ3 the training waits for G (the job $gq)" || echo "ZJ3 no zgen job in the queue: the training waits for the form job only" ;;
    *) gq="$ZJ3_AFTER"; echo "ZJ3 the training waits for the job $gq too" ;;
  esac
  opts=()
  node="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1 | sed -E 's/.*zero_bench on ([^ :]+):.*/\1/')"; node="${node%%.*}"
  [ -z "$node" ] || { opts+=(--host "$node"); echo "ZJ3 the form job goes to $node, the node of the bench (its cache of the spectra)"; }
  keep=(); for v in ZJ3_RUN ZJ3_ENC ZJ3_DATA ZJ3_MEMBER ZJ3_MINUTES ZJ3_ABLATE ZJ3_REHEARSAL; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  out="$(bash "$here/submit.sh" --name zj3form --cpus 28 --mem 64 --hours "${ZJ3_FORM_HOURS:-4}" --no-stage ${opts[@]+"${opts[@]}"} ${dq:+--after "$dq"} -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge3.sh form)" || { echo "$out"; exit 1; }
  echo "$out"
  fid="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out" | tail -1)"
  [ -n "$fid" ] || { echo "ZJ3 FAILED: the form job's id could not be read: queue the training yourself after it (bash cluster/zero_judge3.sh --train-after JOBID)"; exit 1; }
  sleep 2                                                 # two jobs queued in the same second would share one log
  exec bash "$here/zero_judge3.sh" --train-after "$fid${gq:+:$gq}"
fi
if [ "${1:-}" = "--train-after" ]; then
  keep=(); for v in ZJ3_RUN ZJ3_ENC ZJ3_DATA ZJ3_MEMBER ZJ3_MINUTES ZJ3_ABLATE ZJ3_CPU ZJ3_SMALL_MINUTES ZJ3_EVAL_MINUTES; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zj3 --host "${ZJ3_HOST:-gpu01}" --gpus 1 --cpus 12 --mem 48 --hours "${ZJ3_HOURS:-4}" --no-stage ${2:+--after "$2"} -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge3.sh train
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
stage="${1:-}"
P="${CASMI_CPUS:-16}"
W="${ZJ3_WORK:-/scratch_local/$USER/zero-judge}"
comp="$CASMI_MASTER/competition"
mkdir -p "$J" "$W"

cache_of() {   # a cache of the spectra this node has (read only), else one of the judge's own; prints its folder
  local c
  for c in "/scratch_local/$USER/zero-enc/cache" "${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}" "$W/cache"; do
    if [ -s "$c/meta.json" ] && [ -s "$c/rows.parquet" ]; then echo "$c"; return 0; fi
  done
  c="$W/cache"; mkdir -p "$c"
  echo "no cache of the spectra on $(hostname): they are read again into $c" >&2
  "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$c" --procs "$P" >&2 || return 1
  echo "$c"
}

if [ "$stage" = form ]; then
  echo "[$(date -Is)] zero_judge3 form on $(hostname): $P cores, data $X, bits $FM, encoder $E (member $member)"
  [ -s "$X/x_meta.json" ] || { echo "ZJ3 FAILED: no data in $X: the data job of $data_of did not finish (grep -hE 'ZJUDGE|FAILED' \$(ls -t $CASMI_RESULTS/logs/zjdata.*.log | head -1))"; exit 2; }
  grep -q '"rich": 1' "$X/x_meta.json" || { echo "ZJ3 FAILED: the data in $X hold the codes of two bits"; exit 2; }
  zero_env || { echo "ZJ3 FAILED: the environment could not be built on $(hostname)"; exit 1; }
  C="$(cache_of)" || { echo "ZJ3 FAILED: the spectra cache"; exit 1; }
  echo "spectra: $C"
  if [ "${ZJ3_REHEARSAL:-1}" = 1 ]; then
    echo "== 1 rehearsal"
    S="$W/rehearsal-$run"; rm -rf "$S"; mkdir -p "$S"
    { "$ZPY" -m casmi26.zero.judge3 form --cache "$C" --folds "$F" --neg "$M" --data "$X" --out "$S/form" --procs "$P" --limit 300 \
        && "$ZPY" -m casmi26.zero.judge3 train --cache "$C" --data "$X" --form "$S/form" --out "$S/x3" --copy fold --minutes 0.5 --workers 2 \
             --eval-minutes 0.25 --select 2000 --device cpu --batch 16 --enc "$E" --member "$member" --part \
        && "$ZPY" -m casmi26.zero.judge3 train --cache "$C" --data "$X" --form "$S/form" --out "$S/x3" --copy all --workers 2 \
             --device cpu --batch 16 --enc "$E" --member "$member" --part \
        && "$ZPY" -c "import sys; from casmi26.zero import judge3; s = judge3.Scorer(sys.argv[1]); print('ZJUDGE3 rehearsal: the all copy reads back,', s.note)" "$S/x3/judge_all.pt"; \
    } > "$J/rehearsal.log" 2>&1
    rc=$?
    { grep -E "^ZJUDGE3 (form|copy|rehearsal)|parameters" "$J/rehearsal.log"; grep -E "^\[zjudge3.*steps/s" "$J/rehearsal.log" | tail -1; } | cut -c1-260
    [ "$rc" = 0 ] || { tail -40 "$J/rehearsal.log"; echo "ZJ3 FAILED: the rehearsal (whole output in $J/rehearsal.log)"; exit 1; }
    echo "rehearsal: bits, both copies started from E and the Scorer went from the first step to the last file"
  fi
  echo "== 2 the formula's bits of every (candidate, peak)"
  if [ -s "$FM/x_form.json" ] && [ "$FM/x_form.json" -nt "$X/x_meta.json" ] && ! grep -q '"limit": [1-9]' "$FM/x_form.json"; then
    echo "kept: $FM (written after the data)"
  else
    "$ZPY" -m casmi26.zero.judge3 form --cache "$C" --folds "$F" --neg "$M" --data "$X" --out "$FM" --procs "$P" || { echo "ZJ3 FAILED: the formula's bits"; exit 1; }
  fi
  du -sh "$FM"
  echo "ZJ3 form ready: $FM; the training job reads it"
  echo "[$(date -Is)] zero_judge3 form done"
elif [ "$stage" = train ]; then
  echo "[$(date -Is)] zero_judge3 train on $(hostname): $P cores, data $X, bits $FM, encoder $E (member $member), results $J"
  [ -s "$FM/x_form.json" ] || { echo "ZJ3 FAILED: no bits in $FM: the form job did not finish (grep -hE 'ZJUDGE3|ZJ3|FAILED' \$(ls -t $CASMI_RESULTS/logs/zj3form.*.log | head -1))"; exit 2; }
  zero_env || { echo "ZJ3 FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
  dev=cuda
  if [ "$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')" -lt 1 ]; then
    [ "${ZJ3_CPU:-0}" = 1 ] || { echo "ZJ3 FAILED: torch sees no GPU on $(hostname)"; exit 1; }
    dev=cpu                                               # ZJ3_CPU=1: a rehearsal of the job on a node without one
  fi
  C="$(cache_of)" || { echo "ZJ3 FAILED: the spectra cache"; exit 1; }
  echo "spectra: $C"
  export OMP_NUM_THREADS=2
  m="${ZJ3_MINUTES:-30}"; wk=$(( P > 8 ? 6 : 2 ))
  one() {   # name, copy, minutes (0: the fold copy's steps), more options
    local name="$1" copy="$2" min="$3"; shift 3
    echo "-- $name, copy $copy"
    "$ZPY" -m casmi26.zero.judge3 train --cache "$C" --data "$X" --form "$FM" --out "$Z/judge-$name" --copy "$copy" \
      $([ "$min" = 0 ] || echo "--minutes $min") --workers "$wk" --eval-minutes "${ZJ3_EVAL_MINUTES:-2}" --device "$dev" "$@" || { echo "ZJ3 FAILED: $name, the $copy copy"; return 1; }
  }
  one "$run" fold "$m" --enc "$E" --member "$member" || exit 1
  one "$run" all 0 --enc "$E" --member "$member" || exit 1
  ls -lh "$J"
  if [ "${ZJ3_ABLATE:-1}" = 1 ]; then
    one "${run}s" fold "${ZJ3_SMALL_MINUTES:-12}" --lr 5e-4 || echo "ZJ3 warning: ${run}s did not finish (x3 is whole)"
    one "${run}e" fold "$m" --enc "$E" --member "$member" --no-form || echo "ZJ3 warning: ${run}e did not finish (x3 is whole)"
  fi
  "$ZPY" -m casmi26.zero.judge3 compare "base=$Z/judge" "$data_of=$Z/judge-$data_of" "$run=$J" "${run}s=$Z/judge-${run}s" "${run}e=$Z/judge-${run}e"
  echo "ZJ3 results: $J (judge_fold.pt, judge_all.pt); X3 is better than X1 when its margin line beats X1's in first and MRR"
  echo "[$(date -Is)] zero_judge3 train done"
else
  echo "zero_judge3.sh: stage '$stage' is not form or train (from the login node: bash cluster/zero_judge3.sh --submit)" >&2; exit 2
fi
