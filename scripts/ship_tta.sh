#!/usr/bin/env bash
# Way 2, round 2: eleven test-time variants on the 0.492 base (experiments/kaggle/nb/base_0492.ipynb: 0.487 safe copy
# + the public N-1c step). ONE variant per call: one kernel, one submission. The commit run is the smoke run, and in it
# the new cell works on 30 molecules: its "[tta] mode ..." line (printed at the end) must not say FAILED.
#   recall: new structures at ranks 3-5, ranks 1-2 never move (identified molecules never touched)
#     libana     PubChem structures resembling the molecule's best hits among the 2.5 M train spectra (analogs)
#     pcdeep     the 500 most documented (+200 random) PubChem structures of the window, by the two neural scorers + popularity
#     transform  an identified analog changed by one or two steps (methyl, hydroxyl, sugar, acyl, sulfate, prenyl, H2O, H2)
#     formula    the formula whose sub-formulas explain most of the spectra; its structures, most documented first
#     tt2        our two-tower tta2 (offline pipeline) over the whole PubChem window   [first: bash cluster/tt_upload.sh on the cluster]
#   reorder: no new structure
#     spfuse     per-spectrum rank fusion of the two scorers over the first 10 (lambda 0.6)
#     dropout    the scorers on 8 perturbed copies of every spectrum, averaged, over the first 5 (lambda 0.6)
#     cohort     ranks 1-2 swapped when the scorers' preference for rank 2 is >= 2 robust z within its cohort (adduct, CE band)
#     selftrain  our v80 scorer fine-tuned on the identified test molecules, guarded by a held-out check (lambda 0.6)
#   external library
#     extlib75   the external-library overlay's cosine threshold 0.80 -> 0.75 (its comment says 0.85; the code has 0.80)
#     extlib-r2  matches with cosine 0.65-0.80 go to rank 2 (above 0.80: rank 1, as before)
#   bash scripts/ship_tta.sh VARIANT            LAM=0.3 bash scripts/ship_tta.sh dropout        DRY=1: build only, no push
# Log: kout-logs/casmi26-tta-VARIANT.log; kernel robertomanea/casmi26-tta-VARIANT.
set -uo pipefail
M="${1:?which variant (see the header of this script)}"
export S487="${S487:-guhongbin/casmi26-v589-alex0484-extlib}"
BASE="${BASE:-experiments/kaggle/nb/base_0492.ipynb}"     # BASE=.../base_0498.ipynb S487=owner/slug: the variant on the 0.498
bt="$(basename "$BASE" .ipynb)"; bt="${bt#base_}"; mb="0.492"
slug="casmi26-tta-$M"; [ "$bt" != 0492 ] && { slug="casmi26-$bt-tta-$M"; mb="$bt"; }
nb="$BASE"; cell=""
edits=("COMMIT_MODE = 'fast'         # 'smoke'=>COMMIT_MODE = 'smoke'         # 'smoke'")
case "$M" in
  extlib75) edits+=("TAU = 0.80          # Minimum=>TAU = 0.75          # Minimum") ;;
  extlib-r2)
    nb="/tmp/$slug.ipynb"
    python3 - "$BASE" "$nb" <<'PY' || exit 1
import json, sys
base, out = sys.argv[1:3]
nb = json.load(open(base, encoding="utf-8"))
hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "def _apex_extlib_overlay(" in "".join(c["source"])]
assert len(hits) == 1, hits
s = "".join(nb["cells"][hits[0]]["source"])
def rep(a, b):
    global s
    assert s.count(a) == 1, (a, s.count(a))
    s = s.replace(a, b)
rep("    LIB_TAU = 0.90      # Protect queries already strong in pipeline library\n",
    "    LIB_TAU = 0.90      # Protect queries already strong in pipeline library\n"
    "    TAU2 = 0.65         # casmi26: near-miss band, the match goes to rank 2\n    rank2_count = 0\n")
rep("                    new_smis = ([match_smi] + smis)[:25]\n                    promoted_count += 1\n",
    "                    new_smis = ([match_smi] + smis)[:25]\n                    promoted_count += 1\n"
    "            elif match_smi is not None and best_cos >= TAU2 and smis and match_smi != smis[0]:\n"
    "                rest = [s for s in smis if s != match_smi]\n"
    "                new_smis = (rest[:1] + [match_smi] + rest[1:])[:25]\n"
    "                rank2_count += 1\n")
rep("    res_df = sub.copy()\n",
    "    print(f'[apex-extlib] near-miss matches (cosine {TAU2:.2f} to {TAU:.2f}) placed at rank 2: {rank2_count}', flush=True)\n"
    "    res_df = sub.copy()\n")
compile(s, "apex", "exec")
nb["cells"][hits[0]]["source"] = s.splitlines(True)
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
print("external-library cell", hits[0], "patched: cosine 0.65-0.80 -> rank 2")
PY
    ;;
  libana|pcdeep|transform|formula|tt2|spfuse|dropout|cohort|selftrain)
    cell="/tmp/$slug-cell.py"
    { echo "TTA = dict(mode='$M'${LAM:+, lam=$LAM})"; cat scripts/cells/tt_lib.py scripts/cells/tta_lib.py scripts/cells/tta_variants.py; } > "$cell"
    python3 -c "import sys; compile(open(sys.argv[1]).read(), 'cell', 'exec')" "$cell" || exit 1
    echo "cell $cell: $(wc -c < "$cell") bytes, mode $M${LAM:+, lambda $LAM}" ;;
  *) echo "unknown variant $M"; exit 1 ;;
esac
[ "$M" = tt2 ] && export ADD_DATASETS="${ADD_DATASETS:-} robertomanea/casmi26-tt"
if [ -n "${DRY:-}" ]; then echo "DRY: built, not pushed (notebook $nb, edits ${#edits[@]})"; exit 0; fi
mkdir -p kout-logs
NB="$nb" SLUG="$slug" MSG="$mb base + test-time: $M${LAM:+ (lambda $LAM)}" APPEND_CELL="$cell" \
  bash scripts/ship_base0487.sh "${edits[@]}" 2>&1 | tee "kout-logs/$slug.log"
echo "== $M"
grep -ho '\[tta\][^"\\]*\|\[apex-extlib\] near-miss[^"\\]*\|\[apex-extlib\] [A-Za-z]*.*promot[^"\\]*' "kout-$slug"/*.log 2>/dev/null | tail -6
