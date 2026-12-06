#!/usr/bin/env bash
# The generators of lane 5 (casmi26.zero.gen), for the molecules no database holds: G writes a structure one symbol at
# a time, F all of it at once by flow matching. Both read the fingerprint bits the encoder predicts and the mass, and
# train on structures alone, one per GPU in the same job. Two launches:
#   bash cluster/zero_gen.sh --submit-data             # CPU, once, under an hour: the structures they train on
#   bash cluster/zero_gen.sh --submit [--after JOBID]  # GPU: G on GPU 0, F on GPU 1, then the margin test of each
#   needs  the split; for the data, COCONUT and the PubChem table of cluster/zero_db.sh (the data job goes to the node
#          whose scratch has it); for the training, the panel predictions of an encoder (panel_pred_fold.npz: how the
#          encoder is wrong, and the margin test). ZENC_RUN names the encoder's run, as everywhere (ZENC_RUN=ens)
#   gives  $CASMI_RESULTS/zero/gen-data (mols.parquet, vocab.json, data.json: on /work, every node reads it)
#          $CASMI_RESULTS/zero/gen-NAME (gen.pt, gen.json, margin.json, panel_gen.parquet, train.log, rehearsal.log)
# Every structure of the panel and of its margin is taken out of the data, so the margin test measures structures the
# generators have never seen. Before the long runs, a rehearsal of each on its GPU with a tiny model, first step to
# last file: a run whose rehearsal fails does not start, the other does. The log ends with the lines to read (ZGEN).
# Launched again, it trains only what is missing; a run that has its model and no margin test gets the test alone.
# A training that was cut (the node went down, PBS started the job again) goes on from its last saved weights, saved
# every half hour: the minutes they were trained for count as done, and train.log keeps its first part.
# While it trains, from the login node: tail -2 /work/$USER/casmi-results/zero/gen-g1/train.log
# ZGEN_RUNS: the runs, kind:name, the first on GPU 0 and the second on GPU 1 (default "g:g1 f:f1"); ZGEN_MINUTES: the
# minutes of training (default 740: with the margin test the job fits in 15 hours); ZGEN_HOURS, ZGEN_HOST (gpu01);
# ZGEN_N: PubChem structures to draw (default 10000000); ZGEN_ARGS: more options for every training (trials);
# ZGEN_REAL: a folder of $CASMI_RESULTS/zero with held_cond_0.npz and held_cond_1.npz, the conditions an encoder gave
# for training molecules it never saw (cluster/zero_encx.sh for one encoder, cluster/zero_encxw.sh for several read
# as one: ZGEN_REAL=encx-whole): the training shows them from its first step, and the rehearsal reads them too;
# ZGEN_SHARES: the share of the examples that carry one, a number per run (ZGEN_SHARES="0.75 0.5"; default 0.75);
# ZGEN_DEVICES: the GPU of each run, when others fill some of the node's (ZGEN_DEVICES="1 1": both runs on the second);
# ZGEN_PUBCHEM, ZGEN_COCONUT: the tables, when they are not where cluster/zero_db.sh puts them; ZGEN_REBUILD=1: the
# data again; ZGEN_CPU=1: no GPU (rehearsals away from the cluster).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; E="$CASMI_RESULTS/zero/enc${run:+-$run}"; D="${ZGEN_DATA:-$CASMI_RESULTS/zero/gen-data}"
runs=(${ZGEN_RUNS:-g:g1 f:f1})
devs=(${ZGEN_DEVICES:-0 1}); shares=(${ZGEN_SHARES:-}); RD="${ZGEN_REAL:+$CASMI_RESULTS/zero/$ZGEN_REAL}"
keep=(); for v in ZENC_RUN ZGEN_RUNS ZGEN_MINUTES ZGEN_N ZGEN_ARGS ZGEN_REAL ZGEN_SHARES ZGEN_DEVICES ZGEN_PUBCHEM ZGEN_COCONUT ZGEN_REBUILD ZGEN_CPU ZGEN_DATA; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done

check_runs() {
  local item seen=" "
  [ "${#runs[@]}" -ge 1 ] && [ "${#runs[@]}" -le 2 ] || { echo "ZGEN FAILED: one or two runs, kind:name (ZGEN_RUNS=\"g:g1 f:f1\")"; return 2; }
  for item in "${runs[@]}"; do
    case "$item" in g:?*|f:?*) ;; *) echo "ZGEN FAILED: '$item' is not kind:name with kind g (one symbol at a time) or f (flow matching)"; return 2 ;; esac
    case "$seen" in *" ${item#*:} "*) echo "ZGEN FAILED: the name ${item#*:} comes twice"; return 2 ;; esac
    seen="$seen${item#*:} "
  done
  [ "${#shares[@]}" = 0 ] || [ -n "$RD" ] || { echo "ZGEN FAILED: ZGEN_SHARES is for the encoder's conditions: name their folder (ZGEN_REAL=encx-whole)"; return 2; }
  [ "${#shares[@]}" = 0 ] || [ "${#shares[@]}" = "${#runs[@]}" ] || { echo "ZGEN FAILED: ZGEN_SHARES has ${#shares[@]} numbers and there are ${#runs[@]} runs: one share per run"; return 2; }
  for item in ${shares[@]+"${shares[@]}"}; do
    [[ "$item" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo "ZGEN FAILED: '$item' in ZGEN_SHARES is not a share from 0 to 1"; return 2; }
  done
  [ "${#devs[@]}" -ge "${#runs[@]}" ] || { echo "ZGEN FAILED: ZGEN_DEVICES names ${#devs[@]} GPU and there are ${#runs[@]} runs: one per run (ZGEN_DEVICES=\"1 1\")"; return 2; }
  for item in "${devs[@]}"; do case "$item" in ''|*[!0-9]*) echo "ZGEN FAILED: ZGEN_DEVICES names GPUs by number, not '$item'"; return 2 ;; esac; done
  case "${ZGEN_REAL:-}" in */*|.*) echo "ZGEN FAILED: ZGEN_REAL is the name of a folder of $CASMI_RESULTS/zero (encx-whole), not a path"; return 2 ;; esac
}

if [ "${1:-}" = "--submit-data" ]; then
  shift
  [ -s "$F/molecules.parquet" ] || { echo "ZGEN FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
  opts=()
  if [ -z "${ZGEN_PUBCHEM:-}" ] && [ ! -s "$DBW/pubchem_smiles.parquet" ]; then   # not on /work: the node zero_db.sh ran on has it
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    if [ -z "$line" ]; then
      echo "no log of cluster/zero_db.sh in $CASMI_RESULTS/logs: the job looks for the PubChem table on the node PBS gives it"
    else
      node="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\1/' <<<"$line")"; node="${node%%.*}"
      dir="$(sed -E 's/.*zero_db on ([^ :]+): databases in ([^ ]+).*/\2/' <<<"$line")"
      case "$dir" in
        /work/*) echo "zero_db.sh writes the PubChem table to $dir: any node reads it" ;;
        *) opts+=(--host "$node"); echo "the PubChem table is on the scratch of $node ($dir): the data job is queued on that node" ;;
      esac
    fi
  fi
  exec bash "$here/submit.sh" --name zgdata --cpus 28 --mem 96 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_gen.sh --data
fi

if [ "${1:-}" = "--submit" ]; then
  shift
  check_runs || exit $?
  [ -s "$F/molecules.parquet" ] || { echo "ZGEN FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
  [ -s "$D/mols.parquet" ] && [ -s "$D/data.json" ] || { echo "ZGEN FAILED: no structures in $D: launch first  bash cluster/zero_gen.sh --submit-data  (CPU, under an hour) and wait for its ZGEN data lines"; exit 2; }
  [ -s "$E/panel_pred_fold.npz" ] || { echo "ZGEN FAILED: no panel_pred_fold.npz in $E: name an encoder whose fold copy is trained (ZENC_RUN=ens)"; exit 2; }
  hours="${ZGEN_HOURS:-15}"; m="${ZGEN_MINUTES:-740}"; m="${m%.*}"
  [ $(( m + 150 )) -le $(( hours * 60 )) ] || { echo "ZGEN FAILED: $m minutes of training and up to 150 of rehearsal and margin test do not fit in $hours hours: lower ZGEN_MINUTES or raise ZGEN_HOURS (16 at most)"; exit 2; }
  echo "the generators ${runs[*]}: $m minutes of training each, encoder $E, structures $D"
  if [ -n "$RD" ]; then
    [ -s "$RD/held_cond_0.npz" ] && [ -s "$RD/held_cond_1.npz" ] && echo "the encoder's conditions for training molecules: $RD (shares: ${shares[*]:-0.75})" \
      || echo "the encoder's conditions for training molecules are not in $RD yet: the job needs them there when it starts (shares: ${shares[*]:-0.75})"
  fi
  exec bash "$here/submit.sh" --name zgen --host "${ZGEN_HOST:-gpu01}" --gpus "${#runs[@]}" --cpus 30 --mem 128 --hours "$hours" --no-stage "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_gen.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
P="${CASMI_CPUS:-16}"
[ -s "$F/molecules.parquet" ] || { echo "ZGEN FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }

# ---- the data: the structures the generators train on
if [ "${1:-}" = "--data" ]; then
  echo "[$(date -Is)] zero_gen data on $(hostname): $P cores, structures to $D"
  if [ -s "$D/mols.parquet" ] && [ -s "$D/data.json" ] && [ "${ZGEN_REBUILD:-0}" != 1 ]; then
    echo "the structures are there already ($D): nothing is rebuilt (ZGEN_REBUILD=1 builds them again)"
    zero_env || { echo "ZGEN FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
    "$ZPY" -c 'import json, sys; from casmi26.zero import gen; print("\n".join(gen.data_report(json.load(open(sys.argv[1])))))' "$D/data.json"
    exit 0
  fi
  co="${ZGEN_COCONUT:-}"; [ -n "$co" ] || for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
  pc="${ZGEN_PUBCHEM:-}"; [ -n "$pc" ] || for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
  [ -n "$co" ] && echo "COCONUT: $co" || echo "ZGEN warning: no COCONUT table on $(hostname)"
  if [ -n "$pc" ]; then echo "PubChem: $pc"
  else
    where="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1 | sed -E 's/.*(zero_db on [^ ]+ databases in [^ ]+).*/\1/')"
    echo "ZGEN FAILED: no PubChem table visible from $(hostname) ($DBW, $DBS${where:+; $where}): the generators need its millions of structures. Launch the data job on the node that has it (bash cluster/submit.sh --name zgdata --host NODE --cpus 28 --mem 96 --hours 3 --no-stage -- bash cluster/zero_gen.sh --data) or give the file with ZGEN_PUBCHEM=..."
    exit 2
  fi
  zero_env || { echo "ZGEN FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
  free="$(df --output=avail -BM "$(dirname "$D")" 2>/dev/null | tail -1 | tr -dc 0-9)"
  echo "room for the structures (about 500 MB): ${free:-?} MB free where $D is"
  mkdir -p "$D" || { echo "ZGEN FAILED: $D cannot be written"; exit 1; }
  "$ZPY" -m casmi26.zero.gen data --folds "$F" --out "$D.tmp" --pubchem "$pc" ${co:+--coconut "$co"} --pubchem-n "${ZGEN_N:-10000000}" --procs "$P" \
    || { echo "ZGEN FAILED: the structures (if the line above says Disk quota exceeded, /work is full: quota -s)"; rm -rf "$D.tmp"; exit 1; }
  for f in mols.parquet vocab.json data.json; do mv "$D.tmp/$f" "$D/$f" || { echo "ZGEN FAILED: $f could not be moved to $D"; exit 1; }; done
  rmdir "$D.tmp" 2>/dev/null
  ls -lh "$D"
  echo "ZGEN data done: $D. Next: bash cluster/zero_gen.sh --submit"
  echo "[$(date -Is)] zero_gen data done"
  exit 0
fi

# ---- the training: one generator per GPU
check_runs || exit $?
echo "[$(date -Is)] zero_gen on $(hostname): $P cores | ${runs[*]} | encoder $E | structures $D"
[ -s "$D/mols.parquet" ] && [ -s "$D/data.json" ] || { echo "ZGEN FAILED: no structures in $D: launch  bash cluster/zero_gen.sh --submit-data  first"; exit 2; }
pred=(); [ -s "$E/panel_pred_fold.npz" ] && pred=(--pred "$E/panel_pred_fold.npz" --folds "$F") || echo "ZGEN warning: no panel_pred_fold.npz in $E: the default noise, and no margin test"
real=()
if [ -n "$RD" ]; then
  [ -s "$RD/held_cond_0.npz" ] && [ -s "$RD/held_cond_1.npz" ] || { echo "ZGEN FAILED: no held_cond_0.npz and held_cond_1.npz in $RD: the job that writes them (cluster/zero_encxw.sh, cluster/zero_encx.sh) has not ended well; nothing was trained"; exit 2; }
  real=(--real "$RD/held_cond_0.npz" "$RD/held_cond_1.npz"); [ "${#pred[@]}" = 0 ] && real+=(--folds "$F")
  echo "the encoder's conditions for training molecules: $RD, from the first step (shares: ${shares[*]:-0.75})"
fi
zero_env || { echo "ZGEN FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
dev=cuda
if [ "${ZGEN_CPU:-0}" = 1 ]; then dev=cpu
else
  gpus="$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')"
  if [ -z "${ZGEN_DEVICES:-}" ]; then
    [ "${gpus:-0}" -ge "${#runs[@]}" ] || { echo "ZGEN FAILED: torch sees ${gpus:-0} GPU on $(hostname), and ${#runs[@]} runs were asked for"; exit 1; }
  fi
  for d in "${devs[@]:0:${#runs[@]}}"; do
    "$ZPY" -c 'import sys, torch; f, t = torch.cuda.mem_get_info(int(sys.argv[1])); print(f"GPU {sys.argv[1]}: {f / 2**30:.1f} GB free of {t / 2**30:.1f}")' "$d" || { echo "ZGEN FAILED: GPU $d cannot be read on $(hostname) (torch sees ${gpus:-0})"; exit 1; }
  done
fi
WK=$(( (P - 4) / ${#runs[@]} )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
KP=$(( P / ${#runs[@]} )); [ "$KP" -gt 12 ] && KP=12; [ "$KP" -lt 1 ] && KP=1
export OMP_NUM_THREADS=2
[ "$dev" = cpu ] && export OMP_NUM_THREADS=$(( P / ${#runs[@]} > 0 ? P / ${#runs[@]} : 1 ))
vis() { [ "$dev" = cpu ] && echo "" || echo "${devs[$1]}"; }
minutes="${ZGEN_MINUTES:-740}"
test_args() { [ "$1" = g ] && echo "--test-n 300 --test-true 150" || echo "--test-n 150 --test-true 100"; }   # F is slower to sample

one() {   # g kind name: rehearsal, then the run; what is there is left alone
  local g="$1" kind="$2" name="$3" out="$CASMI_RESULTS/zero/gen-$3" rc
  local cond=(${real[@]+"${real[@]}"}); [ "${#real[@]}" -gt 0 ] && [ -n "${shares[$g]:-}" ] && cond+=(--real-share "${shares[$g]}")
  mkdir -p "$out" || { echo "ZGEN FAILED $name: $out cannot be written"; return 1; }
  if [ -s "$out/gen.pt" ] && [ -s "$out/gen.json" ]; then
    if [ -s "$out/margin.json" ] || [ "${#pred[@]}" = 0 ]; then echo "ZGEN $name: trained already, left alone ($out)"; return 0; fi
    echo "[$(date -Is)] $name: the model is there, its margin test is not: the test alone"
    # shellcheck disable=SC2046
    CUDA_VISIBLE_DEVICES="$(vis "$g")" "$ZPY" -m casmi26.zero.gen margin --ckpt "$out/gen.pt" "${pred[@]}" --out "$out" --device "$dev" \
      --procs "$KP" $(test_args "$kind") >> "$out/train.log" 2>&1 || { echo "ZGEN FAILED $name: the margin test (tail $out/train.log)"; tail -5 "$out/train.log"; return 1; }
    return 0
  fi
  local resume=() again=""
  if [ -s "$out/gen.pt" ]; then   # weights and no gen.json: a training that was cut
    resume=(--resume); again="; it goes on from the weights saved $(date -r "$out/gen.pt" '+%m-%d %H:%M')"
  fi
  echo "[$(date -Is)] $name on GPU ${devs[$g]}: rehearsal"
  rm -rf "$out/rehearsal"
  CUDA_VISIBLE_DEVICES="$(vis "$g")" "$ZPY" -m casmi26.zero.gen train --data "$D" --out "$out/rehearsal" --kind "$kind" --name "$name" --steps 40 \
    --dim 64 --layers 2 --heads 4 --ff 128 --batch 32 --workers 2 --device "$dev" "${pred[@]}" --test-n 3 --test-true 3 --test-gold 3 --width 8 --samples 8 \
    --flow-steps 8 --procs 2 ${cond[@]+"${cond[@]}"} > "$out/rehearsal.log" 2>&1
  rc=$?
  if [ "$rc" != 0 ] || [ ! -s "$out/rehearsal/gen.pt" ]; then
    echo "ZGEN FAILED $name: its rehearsal (exit $rc), the run does not start. The end of $out/rehearsal.log:"; tail -15 "$out/rehearsal.log"; return 1
  fi
  rm -rf "$out/rehearsal"
  echo "[$(date -Is)] $name on GPU ${devs[$g]}: rehearsal passed; $minutes minutes of training$again, then the margin test (tail -2 $out/train.log)"
  [ "${#resume[@]}" -gt 0 ] && echo "---- [$(date -Is)] the training goes on" >> "$out/train.log" || : > "$out/train.log"
  # shellcheck disable=SC2046,SC2086
  CUDA_VISIBLE_DEVICES="$(vis "$g")" "$ZPY" -m casmi26.zero.gen train --data "$D" --out "$out" --kind "$kind" --name "$name" --minutes "$minutes" \
    --workers "$WK" --device "$dev" "${pred[@]}" --procs "$KP" $(test_args "$kind") ${resume[@]+"${resume[@]}"} ${cond[@]+"${cond[@]}"} ${ZGEN_ARGS:-} >> "$out/train.log" 2>&1
  rc=$?
  [ "$rc" = 0 ] && [ -s "$out/gen.pt" ] || { echo "ZGEN FAILED $name: the training (exit $rc). The end of $out/train.log:"; tail -15 "$out/train.log"; return 1; }
  echo "[$(date -Is)] $name: done"
}

pids=(); g=0
for item in "${runs[@]}"; do
  one "$g" "${item%%:*}" "${item#*:}" & pids+=($!)
  g=$((g + 1))
done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done

echo "== the lines to read"
for item in "${runs[@]}"; do
  out="$CASMI_RESULTS/zero/gen-${item#*:}"
  if [ -s "$out/train.log" ]; then grep -h '^ZGEN' "$out/train.log" || echo "ZGEN ${item#*:}: no line yet in $out/train.log"
  else echo "ZGEN ${item#*:}: no training log in $out"; fi
done
[ "$bad" = 0 ] && echo "ZGEN done: ${runs[*]}" || echo "ZGEN done with failures: see the lines ZGEN FAILED above"
echo "[$(date -Is)] zero_gen done"
exit "$bad"
