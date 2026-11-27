#!/usr/bin/env bash
# The honest Engine 1 check: E006 on each splitK fold's evaluation molecules, with Engine 1's
# fingerprint models replaced by that fold's model (cluster/engine1_fp.sh), which never saw them;
# the runs pooled as one test, next to a baseline on the same molecules. Two folds at a time, one
# per L4.
#   ROLES SETTING MINUTES [SWAP] [FOLDS] [BASELINE_RUNS] [OPTIONS]
#   SWAP: which of Engine 1's FPNet-type models take the fold model, comma-separated:
#         full1 (the main bank, fpnet_full1), A, B (the feature models fe_A / fe_B of the
#         model_views family; both get the same fold model), D (fe_D, a fine-tuned DreaMS in the
#         shipped set: here replaced by the FPNet fold model, which Engine 1 loads by its checkpoint
#         type, so the D features come from a model that never saw the fold), pc (the PubChem
#         channel's pair fpnet_0 / fpnet_1 of casmi26-v3-models, both the fold model). Default full1.
#   FOLDS: default 0,1,2,3,4.
# BASELINE_RUNS: comma-separated run names under $CASMI_RESULTS/runs (e.g. the main-model-only
# runs of the same folds), else E006 with the shipped models on the same molecules
# (e006-ROLES-SETTING or e006-gold-SETTING).
# OPTIONS, comma-separated: dump (Engine 1's candidates and ranker inputs per molecule to
# $CASMI_RESULTS/e1dump/<kernel>-<roles>-<setting>-f<k>/, then casmi26.e1diag features), grid (each run also replays its
# PubChem merge under every rule of cluster/merge_grid.json, for the calibration). Still shipped,
# whatever SWAP says: Engine 1's ranker and precomputed feature tables, Engine 2's models.
#   bash cluster/submit.sh --name e1chk --gpus 2 --cpus 48 --mem 200 --hours 12 --no-stage -- bash cluster/engine1_check.sh gold+silver c2 360
#   bash cluster/submit.sh --name e1chkab --gpus 2 --cpus 48 --mem 200 --hours 5 --no-stage -- bash cluster/engine1_check.sh gold+silver c2 360 full1,A,B 0,1 e1chk-gold-silver-c2-f0,e1chk-gold-silver-c2-f1
# E1CHK_BASE=dg16: the new base (dmitriigluzdov V16) instead of E006: its data on this node
# (cluster/dg16_env.sh), its models' places inside its bundle dataset, its fold-safe PubChem model also
# swapped (pc), run names dg16chk-..., and each lane waits for its shared GPU to have 12 GB free.
# E1CHK_OVR: more owner/slug/file=PATH overrides for every fold (e.g. an extended pool: cluster/pool_ext_cases.sh).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ "${E1CHK_BASE:-e006}" = dg16 ] && source "$here/dg16_env.sh"
[ "${E1CHK_BASE:-e006}" = b0487 ] && source "$here/b0487_env.sh"   # the 0.487 base: the same models, pinned inside it
source "$here/env.sh"
source "$here/gpu_pick.sh"
cd "$CASMI_REPO"
[ "${E1CHK_BASE:-e006}" = dg16 ] && dg16_master
[ "${E1CHK_BASE:-e006}" = b0487 ] && b0487_master
roles="${1:-gold+silver}" setting="${2:-c2}" m="${3:-360}" swap="${4:-full1}" folds="${5:-0,1,2,3,4}" baseline="${6:-}" opts="${7:-}"
dump=""; grid=""
for o in ${opts//,/ }; do case "$o" in dump) dump=dump ;; grid) grid=1 ;; *) echo "unknown option $o" >&2; exit 2 ;; esac; done
kn="e1chk"; [ "${E1CHK_BASE:-e006}" = dg16 ] && kn="dg16chk"; [ "${E1CHK_BASE:-e006}" = b0487 ] && kn="b0487chk"
[ "$swap" = full1 ] || kn="$kn-${swap//,/}"
kn="$kn${E1CHK_SUFFIX:-}"      # E1CHK_SUFFIX: a variant of the same runs (e.g. -pc200), kept beside them
tag="${roles//+/-}-$setting"
IFS=, read -r -a fl <<< "$folds"
M="$CASMI_RESULTS/engine1-fp/models"
for k in "${fl[@]}"; do [ -f "$M/fold$k-${m}m.pt" ] || { echo "missing $M/fold$k-${m}m.pt" >&2; exit 1; }; done
ovr_for() {   # the overrides for fold k
  local k="$1" o="" f="$M/fold$1-${m}m.pt"
  if [ "${E1CHK_BASE:-e006}" = dg16 ] || [ "${E1CHK_BASE:-e006}" = b0487 ]; then
    local b=dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets
    for s in ${swap//,/ }; do
      case "$s" in
        full1) o+=" $b/casmi26-fpnet-full1/fpnet_full1.pt=$f" ;;
        A) o+=" $b/casmi26-v4b-models/fe_A.pt=$f" ;;
        B) o+=" $b/casmi26-v4b-models/fe_B.pt=$f" ;;
        D) o+=" $b/casmi26-v4b-models/fe_D.pt=$f" ;;
        pc) o+=" $b/casmi26-v3-models/fpnet_0.pt=$f $b/casmi26-v3-models/fpnet_1.pt=$f dmitriigluzdov/casmi26-fold-safe-fpnet/fpnet_fold0.pt=$f" ;;
        *) echo "unknown SWAP item $s" >&2; exit 2 ;;
      esac
    done
    echo "$o ${E1CHK_OVR:-}"; return
  fi
  for s in ${swap//,/ }; do
    case "$s" in
      full1) o+=" ahmedberatozer/casmi26-fpnet-full1/fpnet_full1.pt=$f" ;;
      A) o+=" ahmedberatozer/casmi26-v4b-models/fe_A.pt=$f" ;;
      B) o+=" ahmedberatozer/casmi26-v4b-models/fe_B.pt=$f" ;;
      D) o+=" ahmedberatozer/casmi26-v4b-models/fe_D.pt=$f" ;;
      pc) o+=" ahmedberatozer/casmi26-v3-models/fpnet_0.pt=$f ahmedberatozer/casmi26-v3-models/fpnet_1.pt=$f" ;;
      *) echo "unknown SWAP item $s" >&2; exit 2 ;;
    esac
  done
  echo "$o ${E1CHK_OVR:-}"
}
bash cluster/kaggle_nb.sh                       # no runs: builds the notebook's environment once
mkdir -p "$CASMI_RESULTS/logs" "$CASMI_RESULTS/runs"
lane() {
  local gpu="$1"; shift
  for k in "$@"; do
    wait_gpu "$gpu" 12
    echo "[$(date -Is)] fold $k on GPU $gpu, swapped: $swap (log $CASMI_RESULTS/logs/$kn-$tag-f$k.log)"
    # own temp folder per lane (the simulators keep caches there): the two runs never share writes
    dd=""; [ "$dump" = dump ] && { dd="$CASMI_RESULTS/e1dump/$kn-$tag-f$k"; mkdir -p "$dd"; }
    CASMI_MERGE_GRID="${grid:+$CASMI_REPO/cluster/merge_grid.json}" CASMI_DUMP_E1="$dd" CASMI_TMPDIR="$CASMI_NODE/tmp-gpu$gpu" CUDA_VISIBLE_DEVICES=$gpu CASMI_KERNEL_NAME=$kn \
      CASMI_OVERRIDES="$(ovr_for "$k")" \
      bash cluster/kaggle_nb.sh "$roles:$setting@$k" > "$CASMI_RESULTS/logs/$kn-$tag-f$k.log" 2>&1 \
      || echo "[$(date -Is)] fold $k FAILED: see its log"
  done
}
even=(); odd=(); for i in "${!fl[@]}"; do if (( i % 2 )); then odd+=("${fl[$i]}"); else even+=("${fl[$i]}"); fi; done
# E1CHK_GPUS: the two lanes' GPUs (default "0 1"; one GPU for both lanes, e.g. "1", when two checks share a job)
read -r g0 g1 <<< "${E1CHK_GPUS:-0 1}"; g1="${g1:-$g0}"
if [ "$g0" = "$g1" ]; then lane "$g0" "${fl[@]}"
else lane "$g0" "${even[@]}" & { [ ${#odd[@]} -gt 0 ] && lane "$g1" "${odd[@]}"; } & wait; fi
runs=(); for k in "${fl[@]}"; do r="$CASMI_RESULTS/runs/$kn-$tag-f$k"; [ -f "$r/scores.csv" ] && runs+=("$r"); done
echo "folds scored: ${#runs[@]} of ${#fl[@]}"
[ ${#runs[@]} -gt 0 ] || { echo "no fold run finished: see the logs above" >&2; exit 1; }
if [ -n "$baseline" ]; then base=(); for b in ${baseline//,/ }; do base+=("$CASMI_RESULTS/runs/$b"); done
elif [ "${E1CHK_BASE:-e006}" = dg16 ] || [ "${E1CHK_BASE:-e006}" = b0487 ]; then base=("${runs[@]}")      # no shipped-model baseline on V16 yet
else base=("$CASMI_RESULTS/runs/e006-$tag"); [ -f "${base[0]}/scores.csv" ] || base=("$CASMI_RESULTS/runs/e006-gold-$setting"); fi
echo "baseline (same molecules where it has them): ${base[*]}"
uv run python -m casmi26.kagglenb pool "${runs[@]}" --baseline "${base[@]}" \
  | tee "$CASMI_RESULTS/runs/$kn-$tag-f${folds//,/}-pooled.txt"
if [ "$dump" = dump ]; then
  dds=(); tr=(); for k in "${fl[@]}"; do dds+=("$CASMI_RESULTS/e1dump/$kn-$tag-f$k"); tr+=("$CASMI_RESULTS/runs/$kn-$tag-f$k/truth.csv"); done
  uv run python -m casmi26.e1diag features --dump "${dds[@]}" --truth "${tr[@]}" | tee "$CASMI_RESULTS/runs/$kn-$tag-f${folds//,/}-features.txt"
fi
