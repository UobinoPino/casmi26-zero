#!/usr/bin/env bash
# The judge X of the new pipeline (src/casmi26/zero/judge.py), trained from scratch: a small transformer that reads a
# query's spectra and says what each peak is worth when a candidate's own pieces explain it (frag.py) and when they do
# not. It learns against hard negatives taken from every molecule's own PubChem window (mine.py).
#   data   on the node of the PubChem table, no GPU:
#          1 the training spectra (the cache of zero_rank.sh; built here when this node has none)
#          2 a rehearsal on 300 molecules: negatives, data and both copies for a minute, with the real model: a mistake
#            that would show after an hour shows now
#          3 the negatives of every molecule (20-30 minutes on 28 cores: one fingerprint per PubChem structure that a
#            window reaches); kept when the split has not changed since
#          4 the judge's data: every molecule's structure and its negatives cut into pieces, the code of every
#            (candidate, peak) (about 40 minutes; under 1 GB, on /work, so that the GPU node reads it)
#   train  on a GPU node, one GPU: copy `fold` for ZJUDGE_MINUTES (default 12; it never meets the panel nor its margin
#          and keeps the step that ranks the margin's molecules best), then copy `all` for as many steps
#   gives  $CASMI_RESULTS/zero/judge: mine/ (neg.parquet, neg_mols.parquet, mine.json), xdata/, judge_fold.pt,
#          judge_fold.json, judge_all.pt; the logs end with the lines to read (ZMINE, ZJUDGE)
# From the login node (every option after --submit goes to the first job's submit.sh):
#   bash cluster/zero_judge.sh --submit [--after JOBID]
# queues the two jobs, the training after the data. ZJUDGE_GPU=0 trains on the CPU node, in the data job (about 40
# more minutes, nothing waits for the GPU queue). ZJUDGE_STAGE=data|train queues one of the two.
# Phase 1 reads the judge by itself when it finds it: bash cluster/zero_rank.sh --submit --after <the training job>
# ZJUDGE_ARGS="--layers 6 ..." changes the model (python -m casmi26.zero.judge train -h); ZJUDGE_MINE="--near 8 --soft 8
# --iso 8 --known 8" the negatives; ZJUDGE_FRESH=1 mines and builds again what is already there.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  stage="${ZJUDGE_STAGE:-both}"; gpu="${ZJUDGE_GPU:-1}"
  case "$stage" in both|data|train) ;; *) echo "ZJUDGE_STAGE is data, train or both, not '$stage'" >&2; exit 2 ;; esac
  keep=(); for v in ZJUDGE_ARGS ZJUDGE_MINE ZJUDGE_MINUTES ZJUDGE_FRESH ZJUDGE_GPU ZJUDGE_REHEARSAL; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  id=""
  if [ "$stage" != train ]; then
    opts=()
    if [ ! -s "$DBW/pubchem_smiles.parquet" ]; then   # not on /work: the node zero_db.sh ran on has the table on its scratch
      line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
      if [ -z "$line" ]; then   # the bench read the table: its node has it
        node="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1 | sed -E 's/.*zero_bench on ([^ :]+):.*/\1/')"; node="${node%%.*}"
        if [ -n "$node" ]; then opts+=(--host "$node"); echo "the bench ran on $node: the judge's data are queued there"
        else echo "no log of cluster/zero_db.sh nor of the bench in $CASMI_RESULTS/logs: the job needs the PubChem table and will say so if its node has none"; fi
      else
        node="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\1/' <<<"$line")"; node="${node%%.*}"
        dir="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\2/' <<<"$line")"
        case "$dir" in /work/*) ;; *) opts+=(--host "$node"); echo "the PubChem table is on the scratch of $node: the judge's data are queued there" ;; esac
      fi
    fi
    out="$(bash "$here/submit.sh" --name zjdata --cpus 28 --mem 64 --hours 5 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
      env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge.sh data)" || { echo "$out"; exit 1; }
    echo "$out"
    id="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out" | tail -1)"
    [ "$gpu" = 1 ] && [ "$stage" = both ] || exit 0
    [ -n "$id" ] || { echo "the data job's id could not be read: queue the training yourself, ZJUDGE_STAGE=train bash cluster/zero_judge.sh --submit --after JOBID"; exit 1; }
    set --                                              # the caller's options went to the data job
  fi
  exec bash "$here/submit.sh" --name zjudge --host "${ZJUDGE_HOST:-gpu01}" --gpus 1 --cpus 12 --mem 48 --hours 2 --no-stage \
    ${id:+--after "$id"} "$@" -- env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge.sh train
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
stage="${1:-data}"
F="$CASMI_RESULTS/zero/folds"; J="$CASMI_RESULTS/zero/judge"; M="$J/mine"; X="$J/xdata"
W="${ZJUDGE_WORK:-/scratch_local/$USER/zero-judge}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
gpu="${ZJUDGE_GPU:-1}"
mkdir -p "$J" "$W"

train() {   # the two copies: device, minutes, cache
  local dev="$1" minutes="$2" cache="$3" wk=$(( P > 8 ? 6 : 2 ))
  echo "-- copy fold: $minutes minutes on $dev"
  # shellcheck disable=SC2086
  "$ZPY" -m casmi26.zero.judge train --cache "$cache" --data "$X" --out "$J" --copy fold --minutes "$minutes" --workers "$wk" \
    --eval-minutes 1 --device "$dev" ${ZJUDGE_ARGS:-} || { echo "ZJUDGE FAILED: the fold copy"; return 1; }
  echo "-- copy all: as many steps as the fold copy kept"
  # shellcheck disable=SC2086
  "$ZPY" -m casmi26.zero.judge train --cache "$cache" --data "$X" --out "$J" --copy all --workers "$wk" --device "$dev" ${ZJUDGE_ARGS:-} \
    || { echo "ZJUDGE FAILED: the all copy"; return 1; }
  ls -lh "$J"
  echo "ZJUDGE results: $J"
  echo "ZJUDGE next: bash cluster/zero_rank.sh --submit   (Phase 1 again: it finds $J/judge_fold.pt by itself)"
}

if [ "$stage" = data ]; then
  C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
  mkdir -p "$C"
  echo "[$(date -Is)] zero_judge data on $(hostname): $P cores, results $J, spectra $C, work $W"
  [ -s "$comp/train.parquet" ] || { echo "ZJUDGE FAILED: no train.parquet in $comp"; exit 2; }
  [ -s "$F/molecules.parquet" ] || { echo "ZJUDGE FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
  co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
  pc=""; for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
  [ -n "$pc" ] || { echo "ZJUDGE FAILED: no PubChem table visible from $(hostname) ($DBW, $DBS): queue the job with bash cluster/zero_judge.sh --submit"; exit 2; }
  [ -n "$co" ] && echo "COCONUT: $co" || echo "ZJUDGE warning: no COCONUT table on $(hostname): the known negatives are the training file's only"
  echo "PubChem: $pc"
  zero_env || { echo "ZJUDGE FAILED: the environment could not be built on $(hostname)"; exit 1; }

  echo "== 1 the training spectra"
  "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZJUDGE FAILED: the spectra cache"; exit 1; }

  echo "== 2 rehearsal"
  if [ "${ZJUDGE_REHEARSAL:-1}" = 1 ]; then
    S="$W/rehearsal"; mkdir -p "$S"
    # shellcheck disable=SC2086
    { "$ZPY" -m casmi26.zero.mine --folds "$F" --pubchem "$pc" ${co:+--coconut "$co"} --out "$S/mine" --procs "$P" --limit 300 ${ZJUDGE_MINE:-} \
        && "$ZPY" -m casmi26.zero.judge data --cache "$C" --folds "$F" --neg "$S/mine" --out "$S/xdata" --procs "$P" \
        && "$ZPY" -m casmi26.zero.judge train --cache "$C" --data "$S/xdata" --out "$S/out" --copy fold --minutes 0.5 --workers 2 \
             --eval-minutes 0.2 --select 100 --device cpu ${ZJUDGE_ARGS:-} \
        && "$ZPY" -m casmi26.zero.judge train --cache "$C" --data "$S/xdata" --out "$S/out" --copy all --minutes 0.3 --steps 0 --workers 2 \
             --device cpu ${ZJUDGE_ARGS:-}; } > "$J/rehearsal.log" 2>&1
    rc=$?
    { grep -E "^ZMINE [0-9]|^ZJUDGE (data|copy)" "$J/rehearsal.log"; grep -E "^\[zjudge.*steps/s" "$J/rehearsal.log" | tail -1; } | cut -c1-240
    [ "$rc" = 0 ] || { tail -40 "$J/rehearsal.log"; echo "ZJUDGE FAILED: the rehearsal (nothing was mined; whole output in $J/rehearsal.log)"; exit 1; }
    echo "rehearsal: negatives, data and both copies went from the first step to the last file"
  fi

  echo "== 3 the negatives"
  if [ "${ZJUDGE_FRESH:-0}" != 1 ] && [ -s "$M/mine.json" ] && [ -s "$M/neg.parquet" ] && [ "$M/mine.json" -nt "$F/molecules.parquet" ]; then
    echo "kept: $M (mined after the split was written; ZJUDGE_FRESH=1 mines again)"
    "$ZPY" -c "import json, sys; from casmi26.zero import mine; print('\n'.join(mine.lines(json.load(open(sys.argv[1])))))" "$M/mine.json"
  else
    # shellcheck disable=SC2086
    "$ZPY" -m casmi26.zero.mine --folds "$F" --pubchem "$pc" ${co:+--coconut "$co"} --out "$M" --procs "$P" ${ZJUDGE_MINE:-} \
      || { echo "ZJUDGE FAILED: the negatives"; exit 1; }
  fi

  echo "== 4 the judge's data"
  if [ "${ZJUDGE_FRESH:-0}" != 1 ] && [ -s "$X/x_meta.json" ] && [ "$X/x_meta.json" -nt "$M/neg.parquet" ]; then
    echo "kept: $X (built after the negatives; ZJUDGE_FRESH=1 builds again)"
  else
    "$ZPY" -m casmi26.zero.judge data --cache "$C" --folds "$F" --neg "$M" --out "$X" --procs "$P" || { echo "ZJUDGE FAILED: the judge's data"; exit 1; }
  fi
  du -sh "$M" "$X"
  if [ "$gpu" != 1 ]; then
    echo "== 5 training on this node's CPU (ZJUDGE_GPU=0)"
    train cpu "${ZJUDGE_MINUTES:-40}" "$C" || exit 1
  else
    echo "ZJUDGE data ready: $X; the training job reads it (bash cluster/zero_judge.sh --submit queued it after this one)"
  fi
  echo "[$(date -Is)] zero_judge data done"
elif [ "$stage" = train ]; then
  echo "[$(date -Is)] zero_judge train on $(hostname): $P cores, data $X, results $J"
  [ -s "$X/x_meta.json" ] || { echo "ZJUDGE FAILED: no data in $X: the data job did not finish (grep -hE 'ZMINE|ZJUDGE|FAILED' $CASMI_RESULTS/logs/zjdata.*.log)"; exit 2; }
  zero_env || { echo "ZJUDGE FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
  dev=cuda
  if [ "$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')" -lt 1 ]; then
    [ "${ZJUDGE_CPU:-0}" = 1 ] || { echo "ZJUDGE FAILED: torch sees no GPU on $(hostname) (ZJUDGE_GPU=0 bash cluster/zero_judge.sh --submit trains on the CPU node)"; exit 1; }
    dev=cpu
  fi
  # the spectra: the encoder's cache when this node has it (read only: a training job may be reading it too), else one of the judge's own
  C="/scratch_local/$USER/zero-enc/cache"
  if [ ! -s "$C/meta.json" ] || [ ! -s "$C/rows.parquet" ]; then
    C="$W/cache"; mkdir -p "$C"
    echo "no encoder's cache on $(hostname): the spectra are read again into $C"
    [ -s "$comp/train.parquet" ] || { echo "ZJUDGE FAILED: no train.parquet in $comp"; exit 2; }
    "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZJUDGE FAILED: the spectra cache"; exit 1; }
  fi
  echo "spectra: $C"
  export OMP_NUM_THREADS=2
  [ "$dev" = cpu ] && export OMP_NUM_THREADS="$P"
  train "$dev" "${ZJUDGE_MINUTES:-12}" "$C" || exit 1
  echo "[$(date -Is)] zero_judge train done"
else
  echo "zero_judge.sh: stage '$stage' is not data or train (from the login node: bash cluster/zero_judge.sh --submit)" >&2; exit 2
fi
