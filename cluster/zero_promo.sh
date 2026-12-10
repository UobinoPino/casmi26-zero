#!/usr/bin/env bash
# The promotion of a candidate of PubChem over a first of the known structures, learned (casmi26/zero/promo.py): what
# would take the place of the kernel's step xdocs and its two thresholds set by hand. The job measures it on the lists of
# Phase 1 as zero_errs.sh makes them, out of fold by molecule, with every choice (the columns, the chance a promotion
# asks) made without the fold it is read on, and the hand rule through the same; then it writes one model on every fold.
# No file of Phase 1 is written; the pack is touched only when asked (ZPROMO_PACK, ZPROMO_UPLOAD).
#   needs  Phase 1 (zero_rank.sh: table.parquet, oof.parquet, rank.json), the split, the bench's folder, the
#          documentation's table: docs2.parquet (cluster/zero_docs2.sh: with the names and the patents) when it is
#          there, else docs.parquet (the deposits and the articles alone: the log says which)
#   gives  $CASMI_RESULTS/zero/promo[-NAME][-TAG]: promo_lines.txt (the lines), promo_measure.json, and promo.txt +
#          promo.json (the model and its setting) when a setting gains on the gold with the silver kept
# From the login node (every option after --submit goes to submit.sh):
#   ZENC_RUN=e6s3x bash cluster/zero_promo.sh --submit [--after JOBID]
# The gate that merges the sets, as zero_errs.sh: ZERRS_GATE=rankers:1 | columns:0.5 | constants; left out: the chain the
# pack for Kaggle follows (gate.json of zero/pack-RUN, or of zero/pack-$ZERRS_PACK, e6s35 when that is left out too).
# ZEVID_DOCS=FILE names the documentation's table.
# ZPROMO_TAG=name     the results go to zero/promo-RUN-name (a second measure, like one on docs2.parquet, next to the first)
# ZPROMO_NP=0.5,1,1.5,2,3   the NP-likeness at every weight: the lists alone and with the promotion fitted again on each,
#                     the weight chosen blind both ways; the model written is the one of the weight chosen (its promo.json
#                     says it: the kernel then needs --np that weight). Up to 5 h; give it a ZPROMO_TAG (like np)
# ZPROMO_NP_ONLY=1    with ZPROMO_NP: the lists alone at every weight, no promotion fitted, nothing written but the lines
#                     (promo_np_lines.txt): minutes, not hours
# ZPROMO_KEEP=1       no measure: the model already in the results' folder is the one put in the pack
# ZPROMO_PACK=1       copies promo.txt and promo.json into the run's pack (zero/pack-RUN), where the kernel's step promo
#                     (--after promo) finds them; only into a pack of the same Phase 1
# ZPROMO_FOR=name     the pack the files go to (zero/pack-name); a pack of another Phase 1 takes them only with ZPROMO_ANY=1
# ZPROMO_UPLOAD=1     ZPROMO_PACK, and the pack uploaded again with the two files (cluster/upload_models.sh, as zero_stack.sh)
# The lines to read: grep -hE "^ZPROMO|FAILED" $(ls -t $CASMI_RESULTS/logs/zpromo.*.log | head -1)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=()
  node=""
  line="$(grep -h "zero_bench on " "$CASMI_RESULTS"/logs/zbench.*.log 2>/dev/null | tail -1)"
  [ -n "$line" ] && node="$(sed -E 's/.*zero_bench on ([^ :]+):.*/\1/' <<<"$line")"
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the bench runs on $node: the measure is queued there"; }
  for v in ZENC_RUN ZERRS_GATE ZERRS_PACK ZEVID_DOCS ZPROMO_TAG ZPROMO_KEEP ZPROMO_PACK ZPROMO_FOR ZPROMO_ANY ZPROMO_UPLOAD ZPROMO_NP ZPROMO_NP_ONLY; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  hours=2; [ -n "${ZPROMO_NP:-}" ] && hours=5
  exec bash "$here/submit.sh" --name zpromo --cpus 28 --mem 64 --hours "$hours" --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_promo.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"; R="$CASMI_RESULTS/zero/rank${run:+-$run}"
tag="${ZPROMO_TAG:-}"
case "$tag" in *[!A-Za-z0-9_]*) echo "ZPROMO FAILED: ZPROMO_TAG is letters and digits, like docs2, not '$tag'"; exit 2 ;; esac
O="$CASMI_RESULTS/zero/promo${run:+-$run}${tag:+-$tag}"
to="${ZPROMO_FOR:-$run}"; K="$CASMI_RESULTS/zero/pack${to:+-$to}"; slug="casmi26-zero${to:+-$to}"
P="${CASMI_CPUS:-16}"
keep="${ZPROMO_KEEP:-0}"
npw="${ZPROMO_NP:-}"
[[ -z "$npw" || "$npw" =~ ^([0-9]*\.?[0-9]+)(,[0-9]*\.?[0-9]+)*$ ]] || { echo "ZPROMO FAILED: ZPROMO_NP is weights above 0, like 0.5,1,1.5,2,3, not '$npw'"; exit 2; }
if [ "$keep" = 1 ]; then
  [ -s "$O/promo.txt" ] && [ -s "$O/promo.json" ] || { echo "ZPROMO FAILED: ZPROMO_KEEP=1 and no model in $O (promo.txt, promo.json): run the measure first"; exit 2; }
  echo "[$(date -Is)] zero_promo on $(hostname): no measure (ZPROMO_KEEP=1), the model of $O"
  zero_env || { echo "ZPROMO FAILED: the environment could not be built on $(hostname)"; exit 1; }
else
docs="${ZEVID_DOCS:-}"
if [ -z "$docs" ]; then
  for f in "$CASMI_RESULTS/zero/docs/docs2.parquet" "/scratch_local/$USER/zero-docs/docs2.parquet" \
           "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do [ -s "$f" ] && { docs="$f"; break; }; done
fi
[ -n "$docs" ] && [ -s "$docs" ] || { echo "ZPROMO FAILED: no documentation table (${docs:-$CASMI_RESULTS/zero/docs/docs2.parquet}); ZEVID_DOCS names another"; exit 2; }
case "$docs" in *docs2.parquet) ;; *) echo "ZPROMO the table is $docs: the deposits and the articles alone (bash cluster/zero_docs2.sh --submit builds the one with the names and the patents)" ;; esac
gate="${ZERRS_GATE:-}"
if [ -z "$gate" ]; then                                    # the chain the pack for Kaggle follows
  for f in "$CASMI_RESULTS/zero/pack${run:+-$run}/gate.json" "$CASMI_RESULTS/zero/pack-${ZERRS_PACK:-e6s35}/gate.json"; do
    [ -s "$f" ] || continue
    gate="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s:%g" % (d["by"], float(d["strength"])))' "$f" 2>/dev/null)"
    [ -n "$gate" ] && { echo "the gate of $f: $gate"; break; }
  done
fi
[ "$gate" = "constants" ] && gate=""
case "$gate" in ""|columns:*|rankers:*) ;; *) echo "ZPROMO FAILED: ZERRS_GATE is constants or BY:STRENGTH, BY columns or rankers (rankers:1), not '$gate'"; exit 2 ;; esac
echo "[$(date -Is)] zero_promo on $(hostname): $P cores, Phase 1 in $R, the documentation's table $docs, the gate: ${gate:-the constants of rank.json}, results $O${npw:+, the NP-likeness at $npw}"
[ -s "$F/molecules.parquet" ] || { echo "ZPROMO FAILED: no split in $F"; exit 2; }
[ -s "$R/table.parquet" ] && [ -s "$R/oof.parquet" ] && [ -s "$R/rank.json" ] \
  || { echo "ZPROMO FAILED: Phase 1 did not finish in $R (grep -h 'ZRANK' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
[ -s "$B/reach.csv" ] || { echo "ZPROMO FAILED: no bench in $B"; exit 2; }
zero_env || { echo "ZPROMO FAILED: the environment could not be built on $(hostname)"; exit 1; }
mkdir -p "$O"
"$ZPY" -m casmi26.zero.promo --rank "$R" --folds "$F" --lanes "$B" --out "$O" --docs "$docs" --procs "$P" \
  ${gate:+--gate "$gate"} ${npw:+--np-weights "$npw"} $([ "${ZPROMO_NP_ONLY:-0}" = 1 ] && echo --np-only) $([ "${ZPROMO_ANY:-0}" = 1 ] && echo --any-phase1) || { echo "ZPROMO FAILED: the measure"; exit 1; }
echo "ZPROMO results: $O"
[ "${ZPROMO_NP_ONLY:-0}" = 1 ] && { echo "[$(date -Is)] zero_promo done (the NP-likeness alone: nothing for the pack)"; exit 0; }
fi

# ---- into the pack, when asked and when it is of this Phase 1 (or ZPROMO_ANY=1 says another may take it)
if [ "${ZPROMO_PACK:-0}" != 1 ] && [ "${ZPROMO_UPLOAD:-0}" != 1 ]; then
  [ -s "$O/promo.txt" ] && echo "ZPROMO the model waits in $O (ZPROMO_KEEP=1 ZPROMO_UPLOAD=1 puts it in the pack $slug and uploads it, with no new measure)"
  echo "[$(date -Is)] zero_promo done"; exit 0
fi
[ -s "$O/promo.txt" ] && [ -s "$O/promo.json" ] || { echo "ZPROMO nothing for the pack: the measure wrote no model in $O (no setting gains with the silver kept)"; echo "[$(date -Is)] zero_promo done"; exit 0; }
[ -s "$K/rank.json" ] || { echo "ZPROMO FAILED: no pack in $K (cluster/zero_pack.sh makes it; ZPROMO_FOR=name names another): the model waits in $O"; exit 1; }
told="$("$ZPY" -c '
import json, sys
from casmi26.zero import gate, promo
model, info = promo.load(sys.argv[1])
mark = gate.mark(json.load(open(sys.argv[2])))
reads = promo.reads(info["features"])
print(int(not info.get("phase1") or info["phase1"] == mark), int(bool(info.get("any_phase1"))), ",".join(reads), info["set"], info["cands"], info["tau"],
      "%g" % float(info.get("np_w", 1.0)))' "$O" "$K/rank.json" 2>&1 | tail -1)"
read -r same any reads which cands tau np_w <<<"$told"
case "$same" in 0|1) ;; *) echo "ZPROMO FAILED: the model of $O could not be read ($told)"; exit 1 ;; esac
if [ "$same" != 1 ] && { [ "${ZPROMO_ANY:-0}" != 1 ] || [ "$any" != 1 ]; }; then
  echo "ZPROMO FAILED: the pack $K is of another Phase 1 than the model of $O. Measure on the pack's own run (ZENC_RUN=${to:-NAME}), or measure with ZPROMO_ANY=1 (no ZPROMO_KEEP) to let that pack take this model"; exit 1
fi
for f in promo.txt promo.json; do cp "$O/$f" "$K/$f.tmp" && mv "$K/$f.tmp" "$K/$f" || { echo "ZPROMO FAILED: could not write $K/$f"; exit 1; }; done
echo "ZPROMO in the pack$([ "$same" = 1 ] || echo " (of another Phase 1: ZPROMO_ANY=1)"): $K/promo.txt and promo.json (the columns of the set $which, P's first $cands, a chance of $tau or more, fitted on lists with the NP-likeness at $np_w; it reads $reads)"
case ",$reads," in *,d_syns,*|*,d_pats,*) echo "ZPROMO NOTE: this model reads the names or the patents: the kernel's table (the dataset casmi26-zero-docs) must be docs2.parquet's, or the kernel stops at its start and says so" ;; esac
echo "ZPROMO the kernel needs --docs and --np $np_w (bash scripts/ship_zero.sh ... --mass 1 --docs 0.2 --np $np_w --after promo,...)"
if [ "${ZPROMO_UPLOAD:-0}" != 1 ]; then
  echo "ZPROMO not uploaded (ZPROMO_UPLOAD=1 uploads the pack $slug again with the two files)"
  echo "[$(date -Is)] zero_promo done"; exit 0
fi
owner="${KAGGLE_USERNAME:-$("$ZPY" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZPROMO FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the pack waits in $K"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$K" > "$O/upload.log" 2>&1
rc=$?; tail -3 "$O/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$O/upload.log" || { tail -15 "$O/upload.log" | sed -E "s#$owner#OWNER#g"; echo "ZPROMO FAILED: the upload of $slug (whole output in $O/upload.log); the pack waits in $K"; exit 1; }
echo "ZPROMO uploaded: $slug (ready). On the laptop: bash scripts/ship_zero.sh ... --mass 1 --docs 0.2 --np $np_w --after promo,iso,fr325"
echo "[$(date -Is)] zero_promo done"
