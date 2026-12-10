#!/usr/bin/env bash
# Two architectures in one GPU job, one per GPU: each GPU trains its own list of runs, one after the other, and the two
# lists do not wait for each other. A run is a recipe of cluster/zero_recipes.sh, and gives both copies of its model:
# the fold copy (never meets the panel nor its margin: the one the bench reads) and then, on the same GPU, the all copy
# (every molecule: the one Kaggle reads), stopped where the fold copy chose.
#   ZDUO_GPU0="enc:e1" ZDUO_GPU1="sim:wide sim:base_s1" bash cluster/zero_duo.sh --submit [--after JOBID]
#   needs  on this node, the data cache cluster/zero_enc.sh wrote (never rebuilt: a run must read what the runs it is
#          compared with read); the split; for the encoder's hard decoys and the simulator's checks, the judge's mining
#          ($CASMI_RESULTS/zero/judge/mine)
#          A second phase of the simulator (sim:s3, sim:s3t) starts from a simulator of an earlier job, both copies
#          of which must be there: its fold copy from that fold copy, its all copy from that all copy
#          An encoder that reads simulated spectra (enc:e2, e2a, e2b, e2s) needs a simulator of an earlier job as
#          well, both copies, and the COCONUT table the data cache was built from, where it was then
#          An encoder that reads the wider set (enc:e3s, e3b) needs the generators' table as well (cluster/zero_gen.sh:
#          zero/gen-data/mols.parquet)
#   1 what the runs need, once: the table of the hard decoys (casmi26.zero.hard), every molecule's structure cut
#     (once for every way the night's simulators cut: a recipe that reads more pieces has a folder of its own), the
#     spectra a simulator predicts for COCONUT's natural products (casmi26.zero.simspec: the lines ZSIMSPEC; kept on
#     this node, in the encoder's work folder, while the cache, the simulator and the options are the same)
#   2 a rehearsal of every run on its GPU, with the real model, from the first step to the last file. A recipe that
#     fails there, or (encoder) would not reach ZDUO_FLOOR steps in its minutes (default 20000), gives way to the
#     recipe's next alternative: what is trained is in the log (ZDUO ... recipe) and in the run's recipe.txt
#   3 the runs. A run that fails does not stop the others
#   gives  $CASMI_RESULTS/zero/enc-NAME (enc_fold.pt, enc_fold.json, panel_pred_fold.npz, panel_ranks_fold.csv,
#          enc_all.pt, enc_all.json) and zero/sim-NAME (sim_fold.pt, sim_fold.json, sim_all.pt), each with fold.log,
#          all.log, rehearsal.log and recipe.txt; the log ends with the lines to read (ZDUO, and each run's ZENC or ZSIM)
# While it trains, from the login node: tail -2 /work/$USER/casmi-results/zero/enc-NAME/fold.log
# Launched again with the same names, it trains only what is missing: a run that has both copies is left alone, a run
# that has its fold copy gets its all copy.
# ZDUO_MINUTES: the minutes of every fold copy, instead of the recipes' own; ZDUO_HOURS: the job's wall time (default
# 15); ZDUO_HOST: the node (default gpu01); ZDUO_ENC_ARGS, ZDUO_SIM_ARGS: more options for every run of that kind, after
# the recipe's (trials); ZDUO_S3_FROM: the simulator a second phase starts from (default s2; ZDUO_ISO_FROM for sim:iso, default s3); ZDUO_E2_FROM: the simulator
# that writes the spectra an encoder e2 reads (default s2); ZDUO_E2_LIMIT: how many natural products it writes them for
# (default 200000); ZDUO_COCONUT: the COCONUT table of the cache, when it is no longer where the cache says;
# for the wider set of an encoder e3 (e3s, e3b): ZDUO_E3_MASS: the lowest, median and highest mass of the hidden test
# as the competition describes it (default "157 348 1159"), ZDUO_E3_LIMIT: the structures of PubChem that look like
# natural products (default 300000), ZDUO_E3_MINUTES: the minutes the simulation may take (default 150: what is not
# reached is left out, the structures above 700 Da last), ZDUO_E3_TABLE: the generators' table they are drawn from,
# when it is not zero/gen-data/mols.parquet;
# ZDUO_CPU=1: no GPU (rehearsals away from the cluster).
# ZDUO_SIDE=1: one list on GPU 0 alone (ZDUO_GPU1 empty) of simulators only, each with its two copies side by side:
# the fold copy on GPU 0, the all copy on GPU 1 for the same minutes, keeping a checkpoint every ZDUO_KEEP minutes
# (default 5); then `sim pick` takes the one nearest to the step the fold copy chose. A run takes its minutes once, not
# twice (ZDUO_SIDE=1 ZDUO_GPU0="sim:iso" bash cluster/zero_duo.sh --submit).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
source "$here/zero_recipes.sh"

lane0=(${ZDUO_GPU0:-}); lane1=(${ZDUO_GPU1:-})
SIDE="${ZDUO_SIDE:-0}"
parent_dir() { [ "$1" = base ] && echo "$CASMI_RESULTS/zero/sim" || echo "$CASMI_RESULTS/zero/sim-$1"; }   # where a simulator's copies are
check_runs() {   # every name is a recipe, none comes twice; says the minutes of the longer list
  local seen=" " item g total longest=0 items m pr f spec=0 wide=0
  [ $(( ${#lane0[@]} + ${#lane1[@]} )) -ge 1 ] || { echo 'ZDUO FAILED: nothing to train: ZDUO_GPU0="enc:e1" ZDUO_GPU1="sim:wide sim:base_s1" bash cluster/zero_duo.sh --submit'; return 2; }
  case "$SIDE" in 0) ;; 1)
    [ "${#lane1[@]}" = 0 ] || { echo "ZDUO FAILED: ZDUO_SIDE=1 gives GPU 1 to the all copies of GPU 0's list: leave ZDUO_GPU1 empty"; return 2; }
    for item in "${lane0[@]}"; do [ "${item%%:*}" = sim ] || { echo "ZDUO FAILED: ZDUO_SIDE=1 trains simulators side by side, and $item is not one"; return 2; }; done ;;
    *) echo "ZDUO FAILED: ZDUO_SIDE is 0 or 1, not $SIDE"; return 2 ;; esac
  for g in 0 1; do
    total=25; items=(); [ "$g" = 0 ] && items=(${lane0[@]+"${lane0[@]}"}) || items=(${lane1[@]+"${lane1[@]}"})
    for item in ${items[@]+"${items[@]}"}; do
      recipe "$item" || { echo "ZDUO FAILED: '$item' is not a recipe of cluster/zero_recipes.sh ($RECIPES)"; return 2; }
      case "$item" in enc:base|sim:base) echo "ZDUO FAILED: $item is the run cluster/zero_${item%%:*}.sh trained already: give it another seed (${item}_s1)"; return 2 ;; esac
      case "$seen" in *" $item "*) echo "ZDUO FAILED: the run $item is named twice"; return 2 ;; esac
      seen="$seen$item "
      if [ -n "$R_INIT" ]; then   # a second phase: the simulator it starts from is trained, fold copy and all copy
        pr="$(parent_dir "$R_INIT")"
        for f in sim_fold.pt sim_all.pt; do
          [ -s "$pr/$f" ] || { echo "ZDUO FAILED: $item starts from the simulator $R_INIT, and there is no $f in $pr: train sim:$R_INIT in a job before this one (every rehearsal comes before the first run, so it cannot be in the same job), or name another with ZDUO_S3_FROM"; return 2; }
        done
      fi
      if [ -n "$R_SPEC" ]; then   # simulated spectra: the simulator that writes them is trained, fold copy and all copy
        pr="$(parent_dir "$R_SPEC")"; spec=1; [ -z "$R_WIDE" ] || wide=1
        for f in sim_fold.pt sim_all.pt; do
          [ -s "$pr/$f" ] || { echo "ZDUO FAILED: $item reads the spectra the simulator $R_SPEC predicts for COCONUT's natural products, and there is no $f in $pr: train sim:$R_SPEC in a job before this one, or name another with ZDUO_E2_FROM (a simulator both copies of which are in $CASMI_RESULTS/zero/sim-NAME)"; return 2; }
        done
      fi
      m="${ZDUO_MINUTES:-$R_MIN}"; m="${m%.*}"
      total=$(( total + (SIDE == 1 ? 1 : 2) * ${m:-0} + 12 ))   # two copies (side by side: at once), and the rehearsal
    done
    [ "$total" -gt "$longest" ] && longest="$total"
  done
  [ "$spec" = 1 ] && longest=$(( longest + 45 ))   # the spectra are simulated before either list starts
  [ "$wide" = 1 ] && { m="${ZDUO_E3_MINUTES:-150}"; longest=$(( longest + ${m%.*} - 30 )); }   # the wider set: its own minutes in place of the 45 (and the choice of PubChem's structures)
  LONGEST="$longest"
}

if [ "${1:-}" = "--submit" ]; then
  shift
  check_runs || exit $?
  hours="${ZDUO_HOURS:-15}"
  [ "$LONGEST" -le $(( hours * 60 )) ] || { echo "ZDUO FAILED: the longer list asks for about $LONGEST minutes (two copies per run) and the job has $hours hours (ZDUO_HOURS, 16 at most on the GPU queue): move a run to the next job"; exit 2; }
  keep=(); for v in ZDUO_GPU0 ZDUO_GPU1 ZDUO_MINUTES ZDUO_FLOOR ZDUO_ENC_ARGS ZDUO_SIM_ARGS ZDUO_S3_FROM ZDUO_ISO_FROM ZDUO_E2_FROM ZDUO_E2_LIMIT ZDUO_E3_MASS ZDUO_E3_LIMIT ZDUO_E3_MINUTES ZDUO_E3_TABLE ZDUO_COCONUT ZDUO_CPU ZDUO_REHEARSAL_MINUTES ZDUO_SIDE ZDUO_KEEP ZENC_WORK ZSIM_WORK; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  echo "zero_duo: GPU 0: ${lane0[*]:-nothing} | GPU 1: ${lane1[*]:-$([ "$SIDE" = 1 ] && echo "the all copies of GPU 0's runs, side by side" || echo nothing)} | about $(( LONGEST / 60 )) h $(( LONGEST % 60 )) min for the longer list, $hours hours asked"
  exec bash "$here/submit.sh" --name zduo --host "${ZDUO_HOST:-gpu01}" --gpus 2 --cpus 30 --mem 128 --hours "$hours" --no-stage "$@" -- \
    env "${keep[@]}" bash cluster/zero_duo.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
F="$CASMI_RESULTS/zero/folds"; M="$CASMI_RESULTS/zero/judge/mine"
WE="${ZENC_WORK:-/scratch_local/$USER/zero-enc}"; C="$WE/cache"; H="$WE/hard"
WS="${ZSIM_WORK:-/scratch_local/$USER/zero-sim}"
P="${CASMI_CPUS:-16}"; floor="${ZDUO_FLOOR:-20000}"
check_runs || exit $?
lanes=0; [ "${#lane0[@]}" -ge 1 ] && lanes=$((lanes + 1)); [ "${#lane1[@]}" -ge 1 ] || [ "$SIDE" = 1 ] && lanes=$((lanes + 1))
all_items=(${lane0[@]+"${lane0[@]}"} ${lane1[@]+"${lane1[@]}"})
echo "[$(date -Is)] zero_duo on $(hostname): $P cores | GPU 0: ${lane0[*]:-nothing} | GPU 1: ${lane1[*]:-$([ "$SIDE" = 1 ] && echo "the all copies of GPU 0's runs, side by side" || echo nothing)}"
[ -s "$F/molecules.parquet" ] || { echo "ZDUO FAILED: no split in $F: launch cluster/zero_prep.sh first"; exit 2; }
[ -s "$C/meta.json" ] && [ -s "$C/rows.parquet" ] || { echo "ZDUO FAILED: no data cache in $C on $(hostname): it is written by cluster/zero_enc.sh (the job must run on its node)"; exit 2; }
mkdir -p "$WE" "$WS" || { echo "ZDUO FAILED: $WE and $WS cannot be written"; exit 1; }

zero_env || { echo "ZDUO FAILED: the environment with torch could not be built on $(hostname)"; exit 1; }
dev=cuda
if [ "${ZDUO_CPU:-0}" = 1 ]; then dev=cpu
else
  gpus="$("$ZPY" -c 'import torch; print(torch.cuda.device_count())')"
  need=1; [ "${#lane1[@]}" -ge 1 ] || [ "$SIDE" = 1 ] && need=2
  [ "${gpus:-0}" -ge "$need" ] || { echo "ZDUO FAILED: torch sees ${gpus:-0} GPU on $(hostname), and the lists ask for $need"; exit 1; }
fi
WK=$(( (P - 4) / (lanes > 0 ? lanes : 1) )); [ "$WK" -gt 12 ] && WK=12; [ "$WK" -lt 2 ] && WK=2
export OMP_NUM_THREADS=2
[ "$dev" = cpu ] && export OMP_NUM_THREADS=$(( P / lanes > 0 ? P / lanes : 1 ))
vis() { [ "$dev" = cpu ] && echo "" || echo "$1"; }
neg=(); [ -s "$M/neg.parquet" ] && neg=(--neg "$M")
D="$(mktemp -d)"   # where each list says what it is doing, and what it has done

echo "== 1 what the runs need"
want_hard=0; want_sim=0; want_spec=""; spec_bad=" "
for item in "${all_items[@]}"; do
  recipe "$item"
  case "$item" in sim:*) want_sim=1 ;; esac
  case "$R_ARGS ${R_ALTS[*]:-}" in *--k-hard*) want_hard=1 ;; esac
  [ -z "$R_SPEC" ] || case " $want_spec " in *" $R_SPEC${R_WIDE:+-x} "*) ;; *) want_spec="$want_spec $R_SPEC${R_WIDE:+-x}" ;; esac   # NAME, or NAME-x: the wider set
done
if [ "$want_hard" = 1 ]; then
  if [ -s "$M/neg.parquet" ]; then
    "$ZPY" -m casmi26.zero.hard --neg "$M" --folds "$F" --cache "$C" --out "$H" --procs "$P" \
      || echo "ZDUO warning: the table of the hard decoys could not be made: a recipe that asks for it fails its rehearsal"
  else
    echo "ZDUO warning: no mined negatives in $M (cluster/zero_judge.sh mines them): a recipe that asks for hard decoys fails its rehearsal"
  fi
fi
if [ "$want_sim" = 1 ]; then
  cut_seen="|"   # every recipe and its alternatives say how they cut; `structures` reads that and leaves the rest
  for item in "${all_items[@]}"; do
    case "$item" in sim:*) ;; *) continue ;; esac
    recipe "$item"
    if [ -n "$R_INIT" ]; then   # a second phase reads the structures as its parent was trained on them
      pr="$(parent_dir "$R_INIT")"
      case "$cut_seen" in *"|from $pr|"*) continue ;; esac
      cut_seen="${cut_seen}from $pr|"
      "$ZPY" -m casmi26.zero.sim structures --folds "$F" --out "$WS/structs" --procs "$P" --init "$pr/sim_fold.pt" \
        || echo "ZDUO warning: the structures of $item could not be cut: its run fails"
      continue
    fi
    for cand in "$R_ARGS" ${R_ALTS[@]+"${R_ALTS[@]}"}; do
      full="$cand${ZDUO_SIM_ARGS:+ $ZDUO_SIM_ARGS}"
      case "$cut_seen" in *"|$full|"*) continue ;; esac
      cut_seen="$cut_seen$full|"
      # shellcheck disable=SC2086
      "$ZPY" -m casmi26.zero.sim structures --folds "$F" --out "$WS/structs" --procs "$P" $full \
        || echo "ZDUO warning: the structures of $item could not be cut: its run fails"
    done
  done
  [ "${#neg[@]}" -gt 0 ] && echo "hard negatives for the simulator's checks: $M" || echo "no hard negatives in $M: the simulator's checks say the cosine only"
fi
for s in $want_spec; do   # the spectra the simulator $s predicts for COCONUT's natural products, both copies' (on GPU 0)
  sn="${s%-x}"; more=(${ZDUO_E2_LIMIT:+--limit "$ZDUO_E2_LIMIT"})
  if [ "$s" != "$sn" ]; then   # the wider set: COCONUT over the mass range of the hidden test, and structures of PubChem that look like natural products
    gt="${ZDUO_E3_TABLE:-$CASMI_RESULTS/zero/gen-data/mols.parquet}"; read -r -a e3_mass <<<"${ZDUO_E3_MASS:-157 348 1159}"
    if [ "${#e3_mass[@]}" != 3 ]; then
      spec_bad="$spec_bad$s "; echo "ZDUO warning: the wider set needs three masses (ZDUO_E3_MASS=\"157 348 1159\"), not '${ZDUO_E3_MASS:-}': a run that reads it is not trained"; continue
    fi
    more=(--limit 0 --mass "${e3_mass[@]}" --minutes "${ZDUO_E3_MINUTES:-150}")
    # the structures of PubChem are the smaller part: without them the set is COCONUT over the whole range, and the runs train on that
    if [ -s "$gt" ] && "$ZPY" -m casmi26.zero.simextra --table "$gt" --out "$WE/extra/extra.parquet" --mass "${e3_mass[@]}" --limit "${ZDUO_E3_LIMIT:-300000}"; then
      more+=(--extra "$WE/extra/extra.parquet")
    else
      echo "ZDUO warning: the structures of PubChem that look like natural products could not be chosen from $gt (the lines above say why; ZDUO_E3_TABLE names another table): the wider set is written without them, and the runs train on COCONUT's natural products only"
    fi
  fi
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$(vis 0)" "$ZPY" -m casmi26.zero.simspec --cache "$C" --folds "$F" --sim "$(parent_dir "$sn")" --out "$WE/simspec-$s" \
      --procs "$P" --device "$dev" ${ZDUO_COCONUT:+--coconut "$ZDUO_COCONUT"} ${more[@]+"${more[@]}"} \
    || { spec_bad="$spec_bad$s "; echo "ZDUO warning: the spectra of COCONUT's natural products could not be simulated with the simulator $sn (the lines above say why): a run that reads them is not trained"; }
done
enc_more=(--folds "$F"); [ -s "$H/hard.json" ] && enc_more+=(--hard "$H")

# ---- one run -------------------------------------------------------------------------------------------------
say() { echo "[$(date +%H:%M:%S)] gpu$G $ITEM: $*"; }
put() {   # file, results folder: whole or not at all
  cp "$1" "$2/$(basename "$1").tmp" && mv "$2/$(basename "$1").tmp" "$2/$(basename "$1")" \
    || { rm -f "$2/$(basename "$1").tmp"; say "ZDUO FAILED: $(basename "$1") did not fit in $2 ($(df -h "$2" | tail -1 | awk '{print $4}') free): it stays in $(dirname "$1") on $(hostname)"; return 1; }
}
median_rate() {   # the log's steps a second: the middle one of its windows, the first left out when there are three
  grep -o '[0-9.]* steps/s' "$1" 2>/dev/null | awk '{v[NR] = $1} END {s = (NR > 2) ? 2 : 1; n = 0; for (i = s; i <= NR; i++) a[++n] = v[i];
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (a[j] < a[i]) { t = a[i]; a[i] = a[j]; a[j] = t }
    if (n) print a[int((n + 1) / 2)]; else print 0 }'
}
enc_train() {   # copy, minutes, out, then the options
  local copy="$1" minutes="$2" out="$3"; shift 3
  CUDA_VISIBLE_DEVICES="$(vis "$G")" "$ZPY" -m casmi26.zero.encoder train --cache "$C" --out "$out" --copy "$copy" --minutes "$minutes" \
    --workers "$WK" "$@" "${enc_more[@]}" ${ENC_SIM[@]+"${ENC_SIM[@]}"}
}
enc_spectra() {   # after `recipe`: where the simulated spectra of this run are, when its recipe reads any (SPEC: NAME, or NAME-x for the wider set)
  ENC_SIM=(); SPEC=""; [ -z "$R_SPEC" ] || { SPEC="$R_SPEC${R_WIDE:+-x}"; ENC_SIM=(--sim "$WE/simspec-$SPEC"); }
}
sim_train() {   # copy, out, then the options
  local copy="$1" out="$2"; shift 2
  CUDA_VISIBLE_DEVICES="$(vis "$G")" "$ZPY" -m casmi26.zero.sim train --cache "$C" --folds "$F" --out "$out" --copy "$copy" --device "$dev" "$@"
}
minutes_of() { echo "${ZDUO_MINUTES:-$R_MIN}"; }

rehearse() {   # the run's recipe, tried on its GPU: writes recipe.txt (what the night trains), or fails
  local kind="${ITEM%%:*}" name="${ITEM#*:}" R S cand full main more ok=0 best="" best_rate=0 rate proj mem MIN found=0 PR="" from_fold=() from_all=()
  R="$CASMI_RESULTS/zero/$kind-$name"; mkdir -p "$R" || { say "ZDUO FAILED: $R cannot be written"; return 1; }
  recipe "$ITEM"; MIN="$(minutes_of)"
  if [ -n "$R_INIT" ]; then   # a second phase: each copy from its parent's; one folder holds the phase of one parent
    PR="$(parent_dir "$R_INIT")"; from_fold=(--init "$PR/sim_fold.pt"); from_all=(--init "$PR/sim_all.pt" ${neg[@]+"${neg[@]}"})
    if [ -s "$R/from.txt" ] && [ "$(cat "$R/from.txt")" != "$R_INIT" ]; then
      say "ZDUO FAILED: $R holds this phase started from the simulator $(cat "$R/from.txt"), and this job asks for it from $R_INIT: move that folder away (mv $R $R-from-$(cat "$R/from.txt")), then the same command again"; return 1
    fi
  fi
  enc_spectra
  if [ -n "$SPEC" ]; then case "$spec_bad" in *" $SPEC "*)   # never an earlier job's spectra in place of the ones this job could not write
    say "ZDUO FAILED: the spectra of the simulator $R_SPEC${R_WIDE:+ (the wider set)} could not be written in this job (step 1 of this log says why): nothing is trained for this run"; return 1 ;; esac; fi
  if [ -n "$SPEC" ] && [ -s "$R/spectra.txt" ] && [ "$(cat "$R/spectra.txt")" != "$SPEC" ]; then   # one folder, the spectra of one simulator
    say "ZDUO FAILED: $R holds this run trained on the spectra $(cat "$R/spectra.txt"), and this job asks for $SPEC: move that folder away (mv $R $R-spectra-$(cat "$R/spectra.txt")), then the same command again"; return 1
  fi
  more="${ZDUO_SIM_ARGS:-}"; [ "$kind" = enc ] && more="${ZDUO_ENC_ARGS:-}"
  main="$R_ARGS${more:+ $more}"; main="${main# }"
  if [ -s "$R/${kind}_fold.pt" ] && [ -s "$R/${kind}_fold.json" ] && [ -f "$R/recipe.txt" ]; then
    say "it has its fold copy already (recipe: $(cat "$R/recipe.txt")): no rehearsal"; return 0
  fi
  : > "$R/rehearsal.log"
  local cands=("$R_ARGS" ${R_ALTS[@]+"${R_ALTS[@]}"})
  for cand in "${cands[@]}"; do
    full="$cand${more:+ $more}"; full="${full# }"
    if [ "$kind" = enc ]; then
      S="$WE/rehearsal-duo-gpu$G"; mkdir -p "$S"; : > "$S/fold.out"; : > "$S/all.out"; : > "$S/pick.out"
      echo "==== the recipe: ${full:-as today}" >> "$R/rehearsal.log"
      # shellcheck disable=SC2086
      { enc_train fold "${ZDUO_REHEARSAL_MINUTES:-2}" "$S" --eval-minutes 0.7 --select 300 --log-every 25 $full > "$S/fold.out" 2>&1 \
          && enc_train all 0.7 "$S" --eval-minutes 0.3 --log-every 25 $full > "$S/all.out" 2>&1 \
          && "$ZPY" -m casmi26.zero.encoder pick --out "$S" > "$S/pick.out" 2>&1; } && ok=1 || ok=0
      cat "$S/fold.out" "$S/all.out" "$S/pick.out" >> "$R/rehearsal.log" 2>/dev/null
      if [ "$ok" = 1 ]; then
        rate="$(median_rate "$S/fold.out")"
        [ "$rate" != 0 ] || rate="$("$ZPY" -c 'import json, sys; r = json.load(open(sys.argv[1])); print(round(r["steps"] / max(r["minutes"] * 60, 1e-9), 2))' "$S/enc_fold.json" 2>/dev/null || echo 0)"   # too short for a line of the log
        proj="$(awk -v r="$rate" -v m="$MIN" 'BEGIN { printf "%d", r * m * 60 * 0.95 }')"
        mem="$(grep -o 'GPU memory: peak.*' "$S/fold.out" | tail -1)"
        say "rehearsal of [${full:-as today}]: $rate steps a second, about $proj steps in $MIN minutes${mem:+; $mem}"
        if [ "$proj" -ge "$floor" ]; then found=1; break; fi
        say "  that is under the floor of $floor steps (ZDUO_FLOOR): the next alternative is tried"
        if awk -v a="$rate" -v b="$best_rate" 'BEGIN { exit !(a > b) }'; then best_rate="$rate"; best="$full"; fi
      fi
    else
      S="$WS/rehearsal-duo-gpu$G"; mkdir -p "$S"; : > "$S/fold.out"; : > "$S/all.out"
      echo "==== the recipe: ${full:-as today}" >> "$R/rehearsal.log"
      rm -f "$S/run/sim_fold.json"   # an earlier rehearsal's choice must not lead this one's all copy
      # the recipe's options first: the rehearsal's own minutes and checks are the ones that count here
      # shellcheck disable=SC2086
      { sim_train fold "$S/run" $full --structs "$S/structs" --limit 400 --minutes 0.5 --workers 2 --eval-minutes 0.2 --select 100 --rank-select 30 \
            ${neg[@]+"${neg[@]}"} ${from_fold[@]+"${from_fold[@]}"} > "$S/fold.out" 2>&1 \
          && if [ "$SIDE" = 1 ]; then   # the all copy as the run will train it: on GPU 1, keeping checkpoints, then the choice among them
               rm -f "$S/run/sim_all_picked.pt"
               G=1 sim_train all "$S/run" $full --structs "$S/structs" --limit 400 --minutes 0.5 --workers 2 --keep-every 0.1 ${from_all[@]+"${from_all[@]}"} > "$S/all.out" 2>&1 \
                 && "$ZPY" -m casmi26.zero.sim pick --fold "$S/run/sim_fold.json" --from "$S/run" --out "$S/run/sim_all_picked.pt" >> "$S/all.out" 2>&1
             else
               sim_train all "$S/run" $full --structs "$S/structs" --limit 400 --minutes 0.5 --workers 2 ${from_all[@]+"${from_all[@]}"} > "$S/all.out" 2>&1
             fi; } && ok=1 || ok=0
      cat "$S/fold.out" "$S/all.out" >> "$R/rehearsal.log" 2>/dev/null
      if [ "$ok" = 1 ]; then
        mem="$(grep -o 'GPU memory: peak.*' "$S/fold.out" | tail -1)"
        rate="$(grep -o '[0-9.]* steps/s' "$S/fold.out" | tail -1)"
        say "rehearsal of [${full:-as today}]: ${rate:-it ran}${mem:+; $mem}"
        found=1; break
      fi
    fi
    if [ "$ok" = 0 ]; then
      say "the rehearsal of [${full:-as today}] FAILED (whole output in $R/rehearsal.log): $(grep -v '^\[' "$R/rehearsal.log" | grep -v '^ *$' | tail -1 | cut -c1-220)"
    fi
  done
  if [ "$found" = 0 ]; then
    [ -n "$best" ] || { say "ZDUO FAILED: no recipe of this run passed its rehearsal: nothing is trained for it (see $R/rehearsal.log)"; return 1; }
    full="$best"; say "no recipe reaches the floor: the fastest that ran is trained"
  fi
  echo "$full" > "$R/recipe.txt"
  [ -z "$R_INIT" ] || echo "$R_INIT" > "$R/from.txt"
  [ -z "$SPEC" ] || echo "$SPEC" > "$R/spectra.txt"
  say "ZDUO recipe: ${full:-as today}$([ "$full" = "$main" ] || echo "   (an ALTERNATIVE: the recipe itself asks for [$main])")$([ -z "$R_INIT" ] || echo "   (a second phase: it starts from the simulator $R_INIT, $PR)")$([ -z "$SPEC" ] || echo "   (simulated spectra: the ones of the simulator $R_SPEC${R_WIDE:+, the wider set}, $WE/simspec-$SPEC)")"
}

run_enc() {
  local name="${ITEM#*:}" R O full MIN best f
  R="$CASMI_RESULTS/zero/enc-$name"; O="$WE/out-$name"; mkdir -p "$O"
  recipe "$ITEM"; MIN="$(minutes_of)"; full="$(cat "$R/recipe.txt")"; enc_spectra
  if [ -s "$R/enc_fold.pt" ] && [ -s "$R/enc_fold.json" ]; then
    [ -s "$R/enc_all.pt" ] && { say "both copies are there already: nothing to train"; echo "ZDUO gpu$G $ITEM: both copies were there already ($R)" >> "$D/done.$G"; return 0; }
    cp "$R/enc_fold.json" "$O/enc_fold.json" || { say "ZDUO FAILED: $O cannot be written"; return 1; }
    say "the fold copy is there already: the all copy alone"
  else
    say "fold copy, $MIN minutes (tail -2 $R/fold.log)"; echo "$ITEM fold $R/fold.log" > "$D/now.$G"
    # shellcheck disable=SC2086
    enc_train fold "$MIN" "$O" $full > "$R/fold.log" 2>&1 || { tail -25 "$R/fold.log"; say "ZDUO FAILED: the fold copy (log $R/fold.log)"; return 1; }
    for f in enc_fold.pt enc_fold.json panel_pred_fold.npz panel_ranks_fold.csv; do [ -s "$O/$f" ] && { put "$O/$f" "$R" || return 1; }; done
    say "fold copy done: $(grep -E '^ZENC fold copy:' "$R/fold.log" | tail -1 | cut -c17-); $(grep -E '^\[zenc.*best ' "$R/fold.log" | tail -1 | sed 's/.*| best /best margin MRR@25 /')"
  fi
  best="$("$ZPY" -c 'import json, sys; print(int(json.load(open(sys.argv[1])).get("best_step") or 0))' "$O/enc_fold.json")"
  say "all copy, until the first checkpoint past step $best, the fold copy's choice (tail -2 $R/all.log)"; echo "$ITEM all $R/all.log" > "$D/now.$G"
  # shellcheck disable=SC2086
  enc_train all "$MIN" "$O" --until "$best" $full > "$R/all.log" 2>&1 || { tail -25 "$R/all.log"; say "ZDUO FAILED: the all copy (log $R/all.log); the fold copy is in $R"; return 1; }
  "$ZPY" -m casmi26.zero.encoder pick --out "$O" >> "$R/all.log" 2>&1
  [ -s "$O/enc_all.pt" ] || { say "ZDUO FAILED: no checkpoint of the all copy in $O (log $R/all.log)"; return 1; }
  for f in enc_all.pt enc_all.json; do put "$O/$f" "$R" || return 1; done
  { echo "ZDUO gpu$G $ITEM: both copies in $R | recipe: ${full:-as today} | $(grep -E '^ZENC enc_all.pt' "$R/all.log" | tail -1 | cut -c6-)"
    [ -z "$R_SPEC" ] || for f in fold all; do grep -m1 -o 'simulated spectra: .*' "$R/$f.log" | sed "s/^/ZDUO gpu$G $ITEM, $f copy: /"; done
    [ -z "$R_WIDE" ] || for f in fold all; do grep -m1 -o 'simulated spectra, outside .*\|ZENC warning: --sim-extra .*' "$R/$f.log" | sed "s/^/ZDUO gpu$G $ITEM, $f copy: /"; done
    grep -E "^ZENC" "$R/fold.log"; } >> "$D/done.$G"
  say "done"
}

run_sim() {
  local name="${ITEM#*:}" R O full MIN PR="" from_fold=() from_all=()
  R="$CASMI_RESULTS/zero/sim-$name"; O="$WS/out-$name"; mkdir -p "$O"
  recipe "$ITEM"; MIN="$(minutes_of)"; full="$(cat "$R/recipe.txt")"
  if [ -n "$R_INIT" ]; then   # a second phase: each copy starts from its parent's
    PR="$(parent_dir "$R_INIT")"; from_fold=(--init "$PR/sim_fold.pt"); from_all=(--init "$PR/sim_all.pt" ${neg[@]+"${neg[@]}"})
  fi
  if [ -s "$R/sim_fold.pt" ] && [ -s "$R/sim_fold.json" ]; then
    [ -s "$R/sim_all.pt" ] && { say "both copies are there already: nothing to train"; echo "ZDUO gpu$G $ITEM: both copies were there already ($R)" >> "$D/done.$G"; return 0; }
    cp "$R/sim_fold.json" "$O/sim_fold.json" || { say "ZDUO FAILED: $O cannot be written"; return 1; }
    say "the fold copy is there already: the all copy alone"
  elif [ "$SIDE" = 1 ]; then   # the two copies at once: fold here, all on GPU 1 keeping checkpoints, then the one nearest the fold copy's choice
    say "fold copy on GPU $G and all copy on GPU 1 side by side, $MIN minutes each${R_INIT:+, from the copies of the simulator $R_INIT} (tail -2 $R/fold.log; tail -2 $R/all.log)"
    echo "$ITEM fold $R/fold.log" > "$D/now.$G"; echo "$ITEM all $R/all.log" > "$D/now.1"
    rm -f "$O/sim_fold.json" "$O/sim_all.pt"; mkdir -p "$O/all" || { say "ZDUO FAILED: $O/all cannot be written"; return 1; }
    local pf pa rf ra
    # shellcheck disable=SC2086
    sim_train fold "$O" --structs "$WS/structs" --minutes "$MIN" --workers "$WK" ${neg[@]+"${neg[@]}"} $full ${from_fold[@]+"${from_fold[@]}"} > "$R/fold.log" 2>&1 & pf=$!
    # shellcheck disable=SC2086
    G=1 sim_train all "$O/all" --structs "$WS/structs" --minutes "$MIN" --workers "$WK" --keep-every "${ZDUO_KEEP:-5}" $full ${from_all[@]+"${from_all[@]}"} > "$R/all.log" 2>&1 & pa=$!
    wait "$pf"; rf=$?
    if [ "$rf" != 0 ]; then   # without the fold copy the all copy has no step to stop at
      pkill -P "$pa" 2>/dev/null; kill "$pa" 2>/dev/null; wait "$pa" 2>/dev/null; echo "idle" > "$D/now.1"
      tail -25 "$R/fold.log"; say "ZDUO FAILED: the fold copy (log $R/fold.log); the all copy was stopped"; return 1
    fi
    put "$O/sim_fold.pt" "$R" && put "$O/sim_fold.json" "$R" || return 1
    say "fold copy done: $(grep -E '^ZSIM copy fold' "$R/fold.log" | tail -1 | cut -c6-)"
    wait "$pa"; ra=$?; echo "idle" > "$D/now.1"
    [ "$ra" = 0 ] || { tail -25 "$R/all.log"; say "ZDUO FAILED: the all copy (log $R/all.log); the fold copy is in $R"; return 1; }
    "$ZPY" -m casmi26.zero.sim pick --fold "$O/sim_fold.json" --from "$O/all" --out "$O/sim_all.pt" >> "$R/all.log" 2>&1 \
      || { tail -5 "$R/all.log"; say "ZDUO FAILED: the choice of the all copy's checkpoint (log $R/all.log); the fold copy is in $R"; return 1; }
    put "$O/sim_all.pt" "$R" || return 1
    { echo "ZDUO gpu$G $ITEM: both copies in $R, side by side | recipe: ${full:-as today}${R_INIT:+ | a second phase, from the simulator $R_INIT}"
      grep -E "^ZSIM" "$R/fold.log"; grep -E "^ZSIM" "$R/all.log"; } >> "$D/done.$G"
    say "done"; return 0
  else
    say "fold copy, $MIN minutes${R_INIT:+, from the fold copy of the simulator $R_INIT} (tail -2 $R/fold.log)"; echo "$ITEM fold $R/fold.log" > "$D/now.$G"
    rm -f "$O/sim_fold.json"   # an earlier attempt's choice must not lead this one's all copy
    # shellcheck disable=SC2086
    sim_train fold "$O" --structs "$WS/structs" --minutes "$MIN" --workers "$WK" ${neg[@]+"${neg[@]}"} $full ${from_fold[@]+"${from_fold[@]}"} > "$R/fold.log" 2>&1 \
      || { tail -25 "$R/fold.log"; say "ZDUO FAILED: the fold copy (log $R/fold.log)"; return 1; }
    put "$O/sim_fold.pt" "$R" && put "$O/sim_fold.json" "$R" || return 1
    say "fold copy done: $(grep -E '^ZSIM copy fold' "$R/fold.log" | tail -1 | cut -c6-)"
  fi
  say "all copy, for the steps the fold copy kept (tail -2 $R/all.log)"; echo "$ITEM all $R/all.log" > "$D/now.$G"
  # shellcheck disable=SC2086
  sim_train all "$O" --structs "$WS/structs" --minutes "$MIN" --workers "$WK" $full ${from_all[@]+"${from_all[@]}"} > "$R/all.log" 2>&1 \
    || { tail -25 "$R/all.log"; say "ZDUO FAILED: the all copy (log $R/all.log); the fold copy is in $R"; return 1; }
  put "$O/sim_all.pt" "$R" || return 1
  { echo "ZDUO gpu$G $ITEM: both copies in $R | recipe: ${full:-as today}${R_INIT:+ | a second phase, from the simulator $R_INIT}"
    grep -E "^ZSIM" "$R/fold.log"; grep -E "^ZSIM" "$R/all.log"; } >> "$D/done.$G"
  say "done"
}

lane() {   # the GPU, then its runs: every rehearsal first (a mistake shows in the first minutes), then the runs
  G="$1"; shift
  local bad=0 ready=()
  : > "$D/done.$G"
  for ITEM in "$@"; do
    echo "$ITEM rehearsal $CASMI_RESULTS/zero/${ITEM%%:*}-${ITEM#*:}/rehearsal.log" > "$D/now.$G"
    if rehearse; then ready+=("$ITEM"); else bad=1; echo "ZDUO FAILED gpu$G $ITEM: its rehearsal (nothing was trained for it)" >> "$D/done.$G"; fi
  done
  for ITEM in ${ready[@]+"${ready[@]}"}; do
    if [ "${ITEM%%:*}" = enc ]; then run_enc; else run_sim; fi || { bad=1; echo "ZDUO FAILED gpu$G $ITEM: see the lines above in this log" >> "$D/done.$G"; }
  done
  echo "idle" > "$D/now.$G"
  return "$bad"
}

echo "== 2 the rehearsals, then 3 the runs: $WK workers for each GPU"
( k=0; while sleep 60; do   # every half hour, where the two lists are, in this log too
    k=$((k + 1)); [ $((k % ${ZDUO_BEAT:-30})) = 0 ] || continue
    line="[$(date -Is)]"
    for g in 0 1; do
      [ -s "$D/now.$g" ] || continue
      read -r item copy log < "$D/now.$g"
      [ "$item" = idle ] && { line="$line gpu$g: its list is over |"; continue; }
      line="$line gpu$g $item $copy: $(grep -E 'steps/s|check, step|eval' "$log" 2>/dev/null | tail -1 | cut -c1-150) |"
    done
    echo "$line"
  done ) &
beat=$!; disown "$beat" 2>/dev/null   # not a job of this shell any more: stopping it leaves no line in the log
p0=""; p1=""
[ "${#lane0[@]}" -ge 1 ] && { lane 0 "${lane0[@]}" & p0=$!; }
[ "${#lane1[@]}" -ge 1 ] && { lane 1 "${lane1[@]}" & p1=$!; }
bad=0
[ -n "$p0" ] && { wait "$p0" || bad=1; }
[ -n "$p1" ] && { wait "$p1" || bad=1; }
kill "$beat" 2>/dev/null

echo "== 4 results"
for g in 0 1; do [ -s "$D/done.$g" ] && cat "$D/done.$g"; done
if [ "$bad" = 0 ]; then echo "ZDUO every run has both its copies"
else echo "ZDUO some runs FAILED (the lines above): the same command again trains only what is missing"; fi
echo "ZDUO next: the bench reads the new runs' fold copies (the plan's job 0)"
rm -f "$D"/now.* "$D"/done.*; rmdir "$D" 2>/dev/null
[ "$bad" = 0 ] || exit 1
echo "[$(date -Is)] zero_duo done"
