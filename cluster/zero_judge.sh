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
# ZJUDGE_RUN=name trains another judge next to today's: its data and its two copies go to $CASMI_RESULTS/zero/judge-name
# and nothing of zero/judge, which Phase 1 and the packs read, is touched; the negatives are the ones already mined.
# ZJUDGE_RICH=1 (with a name) gives it the richer codes of casmi26/zero/xrich.py: the class of the bond cut, the
# hydrogens moved, the ion, the other side of the cut. The judge X1 of the plan:
#   ZJUDGE_RUN=x1 ZJUDGE_RICH=1 bash cluster/zero_judge.sh --submit
# (the data now on the CPU queue, about an hour and 3 GB on /work; the training waits for the GPU and takes 25 minutes,
# as today's judge. With ZJUDGE_GPU=0 it trains on the CPU node instead: give it ZJUDGE_MINUTES=75, and the job
# ZJUDGE_HOURS=6.)
# ZJUDGE_SHARES=s2 (with a name and ZJUDGE_RICH=1) puts next to the codes what the simulator s2 predicts on every peak
# for every candidate (casmi26/zero/xshare.py): how much of the spectrum it predicts falls on the peak, how much on no
# peak. The judge learns the comparison that the simulator's cosine fixes by hand. The judge X2 of the plan:
#   ZJUDGE_RUN=x2 ZJUDGE_RICH=1 ZJUDGE_SHARES=s2 bash cluster/zero_judge.sh --submit
# One more job, `shares`, between the data and the training: on the CPU queue (28 cores, no GPU) the two copies of the
# simulator read every candidate of the judge's data and write a byte per (candidate, peak) into zero/judge-x2/shares
# (as many MB as half the codes, on /work). It takes hours: the log says every five minutes how many molecules are
# written and how long is left. A job that is cut loses nothing: ZJUDGE_STAGE=shares launches it again and it goes on
# from the last mark. The data are those of the judge x1 when they are there (the same codes: ZJUDGE_DATA=x1, said at
# the submit; ZJUDGE_DATA=own builds them again). ZJUDGE_SHARES_ON=gpu runs the pass on one GPU with 14 cores instead.
# ZJUDGE_STAGE=shares|train queues one of the jobs.
# ZJUDGE_HALVES=1 (with ZJUDGE_SHARES=s2) is the cross-fit: the simulator's fold copy trained on the very molecules the
# judge's fold copy trains on, so there its bytes are better than on a molecule of the test, and the judge learns to
# trust them too much (the ZXSHARE lines of the pass without halves say by how much). With the halves every molecule is
# read by a simulator that never saw it: s2_h0, the same recipe trained without half 0 of the molecules, and s2_h1,
# without half 1 (cluster/zero_duo.sh trains them: sim:s2_h0 sim:s2_h1, both copies of each). The judge still stands
# next to s2 itself on the bench and on Kaggle. Other names: ZJUDGE_HALVES=NAME0,NAME1. A judge with the halves takes
# a name of its own, so that the bytes of the one without them stay:
#   ZJUDGE_RUN=x2c ZJUDGE_RICH=1 ZJUDGE_SHARES=s2 ZJUDGE_HALVES=1 bash cluster/zero_judge.sh --submit
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

# the two halves of a cross-fit, from ZJUDGE_HALVES: sets hv=(NAME0 NAME1), or hv=() when there is none; says why and
# returns 2 for a value it cannot read, a half that is not trained, or bytes in $1 written the other way
halves_of() {
  hv=(); local v="${ZJUDGE_HALVES:-}" h has=0 want=0 sh="$1"
  if [ -n "$v" ] && [ "$v" != 0 ]; then
    [ -n "${ZJUDGE_SHARES:-}" ] || { echo "ZJUDGE FAILED: ZJUDGE_HALVES needs the simulator's name (ZJUDGE_SHARES=s2): the halves are that simulator's"; return 2; }
    if [ "$v" = 1 ]; then hv=("${ZJUDGE_SHARES}_h0" "${ZJUDGE_SHARES}_h1"); else read -r -a hv <<<"${v//,/ }"; fi
    [ "${#hv[@]}" = 2 ] || { echo "ZJUDGE FAILED: ZJUDGE_HALVES is 1 (the halves ${ZJUDGE_SHARES}_h0 and ${ZJUDGE_SHARES}_h1) or two names with a comma between, not '$v'"; return 2; }
    for h in "${hv[@]}"; do
      [[ "$h" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '$h' is not a simulator's name (ZJUDGE_HALVES)"; return 2; }
      { [ -s "$CASMI_RESULTS/zero/sim-$h/sim_fold.pt" ] && [ -s "$CASMI_RESULTS/zero/sim-$h/sim_all.pt" ]; } || {
        echo "ZJUDGE FAILED: no simulator $h in $CASMI_RESULTS/zero/sim-$h (sim_fold.pt and sim_all.pt): cluster/zero_duo.sh trains it (sim:$h)"; return 2; }
    done
    want=1
  fi
  if [ -s "$sh/x_share.json" ]; then                      # hours of bytes: never written over by a judge that reads them another way
    grep -q '"halves"' "$sh/x_share.json" && has=1
    if [ "$has" != "$want" ]; then
      echo "ZJUDGE FAILED: $sh holds the bytes of a judge $([ "$has" = 1 ] && echo with || echo without) the halves, and this one is $([ "$want" = 1 ] && echo with || echo without) them: give it a name of its own (ZJUDGE_RUN=${ZJUDGE_RUN:-x2}$([ "$want" = 1 ] && echo c || echo n)), so that those bytes stay"
      return 2
    fi
  fi
  return 0
}

if [ "${1:-}" = "--submit" ]; then
  shift
  stage="${ZJUDGE_STAGE:-both}"; gpu="${ZJUDGE_GPU:-1}"; shares="${ZJUDGE_SHARES:-}"; data_of="${ZJUDGE_DATA:-}"
  case "$stage" in both|data|shares|train) ;; *) echo "ZJUDGE_STAGE is data, shares, train or both, not '$stage'" >&2; exit 2 ;; esac
  [[ "${ZJUDGE_RUN:-x}" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '${ZJUDGE_RUN:-}' is not a name for a judge (letters, digits, _)"; exit 2; }
  if [ "${ZJUDGE_RICH:-0}" = 1 ] && [ -z "${ZJUDGE_RUN:-}" ]; then
    echo "ZJUDGE FAILED: ZJUDGE_RICH=1 needs a name (ZJUDGE_RUN=x1): the judge Phase 1 and the packs read today stays as it is"; exit 2
  fi
  if [ -n "$shares" ]; then                               # a judge that reads a simulator: checked here, before anything is queued
    [[ "$shares" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '$shares' is not a simulator's name (ZJUDGE_SHARES=s2)"; exit 2; }
    [ "${ZJUDGE_RICH:-0}" = 1 ] || { echo "ZJUDGE FAILED: ZJUDGE_SHARES=$shares needs ZJUDGE_RICH=1 and a name (ZJUDGE_RUN=x2): the simulator's bytes go next to rich codes"; exit 2; }
    sd="$CASMI_RESULTS/zero/sim"; [ "$shares" = base ] || sd="$sd-$shares"
    { [ -s "$sd/sim_fold.pt" ] && [ -s "$sd/sim_all.pt" ]; } || {
      echo "ZJUDGE FAILED: no simulator $shares in $sd (sim_fold.pt and sim_all.pt): cluster/zero_duo.sh trains it (sim:$shares)"; exit 2; }
    if [ -z "$data_of" ] && [ "${ZJUDGE_RUN:-}" != x1 ] && grep -q '"rich": 1' "$CASMI_RESULTS/zero/judge-x1/xdata/x_meta.json" 2>/dev/null; then data_of=x1; fi
    if [ "$stage" != train ]; then
      halves_of "$CASMI_RESULTS/zero/judge${ZJUDGE_RUN:+-$ZJUDGE_RUN}/shares" || exit 2
      [ "${#hv[@]}" != 2 ] || echo "cross-fit: every molecule is read by the half of $shares that never saw it (${hv[0]} for half 0, ${hv[1]} for half 1)"
    fi
  elif [ "$stage" = shares ]; then
    echo "ZJUDGE FAILED: ZJUDGE_STAGE=shares needs the simulator's name (ZJUDGE_SHARES=s2)"; exit 2
  elif [ -n "${ZJUDGE_HALVES:-}" ] && [ "${ZJUDGE_HALVES:-}" != 0 ]; then
    echo "ZJUDGE FAILED: ZJUDGE_HALVES needs the simulator's name (ZJUDGE_SHARES=s2): the halves are that simulator's"; exit 2
  fi
  [ "$data_of" = own ] && data_of=""
  if [ -n "$data_of" ]; then
    [[ "$data_of" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '$data_of' is not a judge's name (ZJUDGE_DATA=x1)"; exit 2; }
    [ -n "${ZJUDGE_RUN:-}" ] || { echo "ZJUDGE FAILED: ZJUDGE_DATA=$data_of needs a name for this judge (ZJUDGE_RUN=x2)"; exit 2; }
    [ -s "$CASMI_RESULTS/zero/judge-$data_of/xdata/x_meta.json" ] || {
      echo "ZJUDGE FAILED: no data of the judge $data_of in $CASMI_RESULTS/zero/judge-$data_of/xdata (ZJUDGE_DATA=own builds this judge's own)"; exit 2; }
    echo "the data are those of the judge $data_of ($CASMI_RESULTS/zero/judge-$data_of/xdata): no data job"
  fi
  ZJUDGE_DATA="$data_of"
  [ -z "${ZJUDGE_HALVES:-}" ] || ZJUDGE_HALVES="${ZJUDGE_HALVES// /,}"   # one word for the job's command line
  keep=(); for v in ZJUDGE_ARGS ZJUDGE_MINE ZJUDGE_MINUTES ZJUDGE_FRESH ZJUDGE_GPU ZJUDGE_REHEARSAL ZJUDGE_RUN ZJUDGE_RICH ZJUDGE_SHARES ZJUDGE_DATA ZJUDGE_HALVES; do
    [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  id=""
  if [ -n "$data_of" ] && [ "$stage" = data ]; then echo "ZJUDGE: nothing to build (ZJUDGE_STAGE=shares or train)"; exit 0; fi
  if [ -z "$data_of" ] && { [ "$stage" = both ] || [ "$stage" = data ]; }; then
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
    out="$(bash "$here/submit.sh" --name zjdata --cpus 28 --mem 64 --hours "${ZJUDGE_HOURS:-5}" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
      env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge.sh data)" || { echo "$out"; exit 1; }
    echo "$out"
    id="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out" | tail -1)"
    [ "$stage" = both ] || exit 0
    [ -n "$shares" ] || [ "$gpu" = 1 ] || exit 0          # ZJUDGE_GPU=0: the data job trains on its node
    [ -n "$id" ] || { echo "the data job's id could not be read: queue the next job yourself, ZJUDGE_STAGE=${shares:+shares}${shares:-train} bash cluster/zero_judge.sh --submit --after JOBID"; exit 1; }
    set --                                              # the caller's options went to the data job
  fi
  if [ -n "$shares" ] && [ "$stage" != train ]; then     # the simulator's bytes: hours on the CPU queue, or on one GPU
    if [ "${ZJUDGE_SHARES_ON:-cpu}" = gpu ]; then res=(--host "${ZJUDGE_HOST:-gpu01}" --gpus 1 --cpus 14 --mem 64 --hours "${ZJUDGE_SHARES_HOURS:-14}")
    else res=(--cpus 28 --mem 64 --hours "${ZJUDGE_SHARES_HOURS:-40}"); fi
    out="$(bash "$here/submit.sh" --name zjshare "${res[@]}" --no-stage ${id:+--after "$id"} "$@" -- \
      env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge.sh shares)" || { echo "$out"; exit 1; }
    echo "$out"
    id="$(sed -n 's/^job \([^,]*\),.*/\1/p' <<<"$out" | tail -1)"
    [ "$gpu" = 1 ] && [ "$stage" = both ] || exit 0       # ZJUDGE_GPU=0: the shares job trains on its node
    [ -n "$id" ] || { echo "the shares job's id could not be read: queue the training yourself, ZJUDGE_STAGE=train bash cluster/zero_judge.sh --submit --after JOBID"; exit 1; }
    set --
  fi
  exec bash "$here/submit.sh" --name zjudge --host "${ZJUDGE_HOST:-gpu01}" --gpus 1 --cpus 12 --mem 48 --hours 2 --no-stage \
    ${id:+--after "$id"} "$@" -- env ${keep[@]+"${keep[@]}"} bash cluster/zero_judge.sh train
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
stage="${1:-data}"
run="${ZJUDGE_RUN:-}"
[[ "${run:-x}" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '$run' is not a name for a judge (letters, digits, _)"; exit 2; }
rich=()
if [ "${ZJUDGE_RICH:-0}" = 1 ]; then
  [ -n "$run" ] || { echo "ZJUDGE FAILED: ZJUDGE_RICH=1 needs a name (ZJUDGE_RUN=x1): the judge Phase 1 and the packs read today stays as it is"; exit 2; }
  rich=(--rich)
fi
shares="${ZJUDGE_SHARES:-}"; data_of="${ZJUDGE_DATA:-}"; [ "$data_of" = own ] && data_of=""
if [ -n "$shares" ]; then
  [[ "$shares" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '$shares' is not a simulator's name (ZJUDGE_SHARES=s2)"; exit 2; }
  [ "${#rich[@]}" -gt 0 ] || { echo "ZJUDGE FAILED: ZJUDGE_SHARES=$shares needs ZJUDGE_RICH=1 and a name (ZJUDGE_RUN=x2): the simulator's bytes go next to rich codes"; exit 2; }
fi
[[ "${data_of:-x}" =~ ^[A-Za-z0-9_]+$ ]] || { echo "ZJUDGE FAILED: '$data_of' is not a judge's name (ZJUDGE_DATA=x1)"; exit 2; }
{ [ -z "$data_of" ] || [ -n "$run" ]; } || { echo "ZJUDGE FAILED: ZJUDGE_DATA=$data_of needs a name for this judge (ZJUDGE_RUN=x2)"; exit 2; }
F="$CASMI_RESULTS/zero/folds"; J="$CASMI_RESULTS/zero/judge${run:+-$run}"; M="$CASMI_RESULTS/zero/judge/mine"; X="$J/xdata"
[ -n "$data_of" ] && X="$CASMI_RESULTS/zero/judge-$data_of/xdata"      # the same codes as another judge's: its data are read, not built again
SD="$CASMI_RESULTS/zero/sim"; [ -z "$shares" ] || [ "$shares" = base ] || SD="$SD-$shares"
SH="$J/shares"                                                        # the simulator's bytes, next to the data's codes
W="${ZJUDGE_WORK:-/scratch_local/$USER/zero-judge}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
gpu="${ZJUDGE_GPU:-1}"
mkdir -p "$J" "$W"

train() {   # the two copies: device, minutes, cache
  local dev="$1" minutes="$2" cache="$3" wk=$(( P > 8 ? 6 : 2 )) with=()
  if [ -n "$shares" ]; then
    [ -s "$SH/x_share.json" ] || { echo "ZJUDGE FAILED: the simulator's bytes in $SH are not whole: the shares job did not finish (grep -hE 'zxs|ZXSHARE|FAILED' $CASMI_RESULTS/logs/zjshare.*.log | tail; ZJUDGE_STAGE=shares launches it again and it goes on)"; return 1; }
    with=(--shares "$SH")
    echo "the judge reads the simulator $shares next to the codes: $SH"
  fi
  echo "-- copy fold: $minutes minutes on $dev"
  # shellcheck disable=SC2086
  "$ZPY" -m casmi26.zero.judge train --cache "$cache" --data "$X" --out "$J" --copy fold --minutes "$minutes" --workers "$wk" \
    --eval-minutes 1 --device "$dev" ${with[@]+"${with[@]}"} ${ZJUDGE_ARGS:-} || { echo "ZJUDGE FAILED: the fold copy"; return 1; }
  echo "-- copy all: as many steps as the fold copy kept"
  # shellcheck disable=SC2086
  "$ZPY" -m casmi26.zero.judge train --cache "$cache" --data "$X" --out "$J" --copy all --workers "$wk" --device "$dev" \
    ${with[@]+"${with[@]}"} ${ZJUDGE_ARGS:-} || { echo "ZJUDGE FAILED: the all copy"; return 1; }
  ls -lh "$J"
  echo "ZJUDGE results: $J"
  if [ -n "$run" ]; then echo "ZJUDGE next: the judge $run is measured next to today's on the same candidates (cluster/zero_rank.sh with ZRANK_JUDGES)"
  else echo "ZJUDGE next: bash cluster/zero_rank.sh --submit   (Phase 1 again: it finds $J/judge_fold.pt by itself)"; fi
}

if [ "$stage" = data ]; then
  [ -z "$data_of" ] || { echo "ZJUDGE FAILED: the data are those of the judge $data_of ($X): nothing to build (ZJUDGE_STAGE=shares or train)"; exit 2; }
  C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
  mkdir -p "$C"
  echo "[$(date -Is)] zero_judge data on $(hostname): $P cores, results $J, spectra $C, work $W${run:+, the judge $run}${rich[0]:+, rich codes}"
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
    S="$W/rehearsal${run:+-$run}"; mkdir -p "$S"
    # shellcheck disable=SC2086
    { "$ZPY" -m casmi26.zero.mine --folds "$F" --pubchem "$pc" ${co:+--coconut "$co"} --out "$S/mine" --procs "$P" --limit 300 ${ZJUDGE_MINE:-} \
        && "$ZPY" -m casmi26.zero.judge data --cache "$C" --folds "$F" --neg "$S/mine" --out "$S/xdata" --procs "$P" ${rich[@]+"${rich[@]}"} \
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
  same=1   # data built with the other codes are not this judge's
  if [ -s "$X/x_meta.json" ]; then
    if grep -q '"rich": 1' "$X/x_meta.json"; then [ "${#rich[@]}" -gt 0 ] || same=0; else [ "${#rich[@]}" = 0 ] || same=0; fi
  fi
  if [ "${ZJUDGE_FRESH:-0}" != 1 ] && [ "$same" = 1 ] && [ -s "$X/x_meta.json" ] && [ "$X/x_meta.json" -nt "$M/neg.parquet" ]; then
    echo "kept: $X (built after the negatives; ZJUDGE_FRESH=1 builds again)"
  else
    [ "$same" = 1 ] || echo "the data in $X were built with the other codes: built again"
    "$ZPY" -m casmi26.zero.judge data --cache "$C" --folds "$F" --neg "$M" --out "$X" --procs "$P" ${rich[@]+"${rich[@]}"} \
      || { echo "ZJUDGE FAILED: the judge's data"; exit 1; }
  fi
  du -sh "$M" "$X"
  if [ -n "$shares" ]; then
    echo "ZJUDGE data ready: $X; the shares job reads it (bash cluster/zero_judge.sh --submit queued it after this one)"
  elif [ "$gpu" != 1 ]; then
    echo "== 5 training on this node's CPU (ZJUDGE_GPU=0)"
    train cpu "${ZJUDGE_MINUTES:-40}" "$C" || exit 1
  else
    echo "ZJUDGE data ready: $X; the training job reads it (bash cluster/zero_judge.sh --submit queued it after this one)"
  fi
  echo "[$(date -Is)] zero_judge data done"
elif [ "$stage" = shares ]; then
  echo "[$(date -Is)] zero_judge shares on $(hostname): $P cores, data $X, simulator $SD, bytes $SH${run:+, the judge $run}"
  [ -n "$shares" ] || { echo "ZJUDGE FAILED: the stage shares needs the simulator's name (ZJUDGE_SHARES=s2)"; exit 2; }
  [ -s "$X/x_meta.json" ] || { echo "ZJUDGE FAILED: no data in $X: the data job did not finish (grep -hE 'ZMINE|ZJUDGE|FAILED' $CASMI_RESULTS/logs/zjdata.*.log)"; exit 2; }
  grep -q '"rich": 1' "$X/x_meta.json" || { echo "ZJUDGE FAILED: the data in $X hold the codes of two bits: the simulator's bytes go next to rich codes"; exit 2; }
  [ -s "$M/neg.parquet" ] || { echo "ZJUDGE FAILED: no negatives in $M: the data in $X were built from them"; exit 2; }
  { [ -s "$SD/sim_fold.pt" ] && [ -s "$SD/sim_all.pt" ]; } || { echo "ZJUDGE FAILED: no simulator $shares in $SD (sim_fold.pt and sim_all.pt): cluster/zero_duo.sh trains it (sim:$shares)"; exit 2; }
  halves_of "$SH" || exit 2
  HV=(); [ "${#hv[@]}" != 2 ] || HV=(--halves "$CASMI_RESULTS/zero/sim-${hv[0]}" "$CASMI_RESULTS/zero/sim-${hv[1]}")
  zero_env || { echo "ZJUDGE FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
  dev=cpu; wk="$P"
  if [ "$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')" -ge 1 ]; then dev=cuda; wk=$(( P > 3 ? P - 2 : 1 )); fi
  # the spectra: a cache this node has (read only), else one of the judge's own
  C=""; for c in "/scratch_local/$USER/zero-enc/cache" "${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}" "$W/cache"; do
    if [ -s "$c/meta.json" ] && [ -s "$c/rows.parquet" ]; then C="$c"; break; fi; done
  if [ -z "$C" ]; then
    C="$W/cache"; mkdir -p "$C"
    echo "no cache of the spectra on $(hostname): they are read again into $C"
    [ -s "$comp/train.parquet" ] || { echo "ZJUDGE FAILED: no train.parquet in $comp"; exit 2; }
    "$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZJUDGE FAILED: the spectra cache"; exit 1; }
  fi
  echo "spectra: $C; the two copies of the simulator $shares on $dev, $wk workers$([ "${#hv[@]}" != 2 ] || echo "; cross-fit with the halves ${hv[0]} and ${hv[1]}")"
  export OMP_NUM_THREADS=1                                # a worker a core; on a GPU the main process only moves batches
  mkdir -p "$SH"
  "$ZPY" -m casmi26.zero.xshare --cache "$C" --folds "$F" --neg "$M" --data "$X" --sim "$SD" --out "$SH" --workers "$wk" --device "$dev" ${HV[@]+"${HV[@]}"} \
    || { echo "ZJUDGE FAILED: the simulator's bytes (what is written is kept: ZJUDGE_STAGE=shares launches the job again and it goes on from the last mark)"; exit 1; }
  du -sh "$SH"
  if [ "$gpu" != 1 ]; then
    echo "== training on this node's CPU (ZJUDGE_GPU=0)"
    export OMP_NUM_THREADS="$P"
    train cpu "${ZJUDGE_MINUTES:-40}" "$C" || exit 1
  else
    echo "ZJUDGE shares ready: $SH; the training job reads them (bash cluster/zero_judge.sh --submit queued it after this one)"
  fi
  echo "[$(date -Is)] zero_judge shares done"
elif [ "$stage" = train ]; then
  echo "[$(date -Is)] zero_judge train on $(hostname): $P cores, data $X, results $J${run:+, the judge $run}${shares:+, with the simulator $shares}"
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
  echo "zero_judge.sh: stage '$stage' is not data, shares or train (from the login node: bash cluster/zero_judge.sh --submit)" >&2; exit 2
fi
