#!/usr/bin/env bash
# The PubChem lane rebuilt on the gold molecules (plan, step 3b): the whole mass window of the PubChem tier, the first
# N by fingerprint with a model of ours that has not seen the gold, then the pipeline's GLACIER on them. The pinned
# pipeline stops at the fingerprint: its lane gives 25 candidates per molecule that GLACIER never sees.
# The gold molecules and spectra are those of cluster/gl_lib_gate.sh (its folder must exist: job glgate).
#   bash cluster/submit.sh --name pcgate --host gpu01 --gpus 1 --cpus 30 --mem 64 --hours 2 --no-stage -- bash cluster/gl_pc_gate.sh
#   PC_DEPTH=200 candidates per molecule shown to GLACIER | PC_FP=<prefix> the predictions to use (PREFIX.csv + .npz of
#   casmi26.fpnet2 predict; default: the held-out model with the best gold MRR among engine1-fp-k3/models/queries and
#   /scratch_local/$USER/c3/fpvar, never pub-* or *_all*: those saw the gold) | PC_TAG=v2 (v1 was built with an `all`
#   model by mistake: its fingerprint rows are not held out) | GATE_TAG=v1 | PC_HOURS=1.5 GLACIER's time
# Reading the table (one row per order and depth N; an answer outside the first N counts 0):
#   N=25, gl against fingerprint   the offline twin of the board probe `ranked` against 0.060 (the lane in its own
#                                  order): does GLACIER order the lane's 25 better than the fingerprint?
#   gl at N=200 against N=25       what showing GLACIER more than 25 candidates is worth
#   held at N=200                  the share of answers the fingerprint brings into the first 200: when it is low the
#                                  limit is the fingerprint (plan, step 4), not the judge
# Then the margins of the decision cell's gate for this lane (gl_pc_gate.py margins; lines PCMARGIN and two tables). A job
# launched again on a finished folder only prints the tables again (nothing is rebuilt or judged twice).
# The gold structures may have been in GLACIER's training: its rows are the best case. The fingerprint rows are fair.
# Result: the log (PCBUILD, PCGATE lines, two tables) and $CASMI_RESULTS/gl_pc_gate/<tag>/
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
dg16_master > /dev/null || { echo "V16's data is not on this node (dg16_master failed)"; exit 2; }
bash cluster/kaggle_nb.sh > /dev/null || { echo "the notebook's environment could not be built"; exit 2; }
kenv="$CASMI_NODE/kenv"
B="$CASMI_MASTER/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
ICE="$(dirname "$(find "$B" -name ice_runner.py 2>/dev/null | head -1)")"; GL="$(dirname "$(find "$B" -name gl_runner.py 2>/dev/null | head -1)")"
[ -f "$GL/gl_runner.py" ] && [ -f "$ICE/ice_runner.py" ] || { echo "gl_runner.py or ice_runner.py not found under $B"; exit 2; }
S="$CASMI_RESULTS/gl_lib_gate/${GATE_TAG:-v1}"
[ -s "$S/truth.json" ] && [ -s "$S/test.parquet" ] || { echo "no finished gate folder at $S: run cluster/gl_lib_gate.sh first"; exit 2; }
ds=""                                            # the fingerprint's datasets: the first master, or the node's mirror of it
for d in "/work/$USER/casmi-data/datasets/ahmedberatozer" "$CASMI_MASTER/datasets/ahmedberatozer" "$CASMI_NODE/data/datasets/ahmedberatozer"; do
  [ -s "$d/casmi26-pubchem-tier/pc_mass.npy" ] && [ -s "$d/casmi26-v2-pool/pool_meta.parquet" ] && [ -d "$d/casmi26-v3-models/code/casmi" ] && { ds="$d"; break; }
done
[ -n "$ds" ] || { echo "casmi26-pubchem-tier, casmi26-v2-pool and casmi26-v3-models/code not found together under /work/$USER/casmi-data, $CASMI_MASTER or $CASMI_NODE/data (datasets/ahmedberatozer)"; exit 2; }
"$kenv/bin/python" -c "import rdkit" 2>/dev/null || "$kenv/bin/pip" install -q --no-index --no-deps \
  "$(ls "${ds%/ahmedberatozer}"/metric/rdkit-2026-3-3-wheel/rdkit-2026.3.3-cp312-*.whl 2>/dev/null | head -1)" \
  || { echo "rdkit is not in the notebook's environment and its wheel was not found"; exit 2; }
code="$CASMI_NODE/fpn2-k3/code"; mkdir -p "$CASMI_NODE/fpn2-k3"
[ -s "$code/casmi/chem.py" ] || PYTHONPATH="$CASMI_REPO/src" "$kenv/bin/python" -m casmi26.fpnet2 code --v3code "$ds/casmi26-v3-models/code" --dest "$code" > /dev/null \
  || { echo "the fingerprint code could not be prepared in $code"; exit 2; }   # left alone when it is there: another job may be using it
G="$CASMI_RESULTS/gl_pc_gate/${PC_TAG:-v2}"; mkdir -p "$G"
P="${CASMI_CPUS:-16}"
echo "[$(date -Is)] gl_pc_gate on $(hostname) | datasets $ds | gate $S | out $G"
if [ ! -s "$G/build.json" ]; then
  "$kenv/bin/python" "$here/gl_pc_gate.py" build --src "$S" --out "$G" --code "$code" --pool "$ds/casmi26-v2-pool" \
    --pc "$ds/casmi26-pubchem-tier" --bits "$ds/casmi26-v2-pool/fp_bits.npy" --depth "${PC_DEPTH:-200}" \
    --procs "$((P > 4 ? P - 2 : 2))" ${PC_FP:+--force "$PC_FP"} \
    --fp "$CASMI_RESULTS/engine1-fp-k3/models/queries" "/scratch_local/$USER/c3/fpvar" || { echo "BUILD FAILED"; exit 1; }
else
  echo "the candidates are already built:"; cat "$G/build.json"; echo
fi
"$kenv/bin/python" "$here/gl_dir_judge.py" "$G" "$ICE" "$GL" "$CASMI_NODE/gate_site" "${PC_HOURS:-1.5}" "${PC_BATCH:-12000}"
[ -s "$G/gl.json" ] || { echo "GLACIER left no scores"; exit 1; }
"$kenv/bin/python" "$here/gl_pc_gate.py" score --dir "$G" --judge gl
if [ -s "$S/gl.json" ]; then      # the gate's margins for this lane: the pool is played by the gate folder's COCONUT decoys
  "$kenv/bin/python" "$here/gl_pc_gate.py" margins --dir "$G" --list "$S" --judge gl || echo "margins failed"
else
  echo "no $S/gl.json: the margins table needs the gate folder's GLACIER scores"
fi
SET="${PC_SET:-$CASMI_RESULTS/c3/c3_set.parquet}"   # has GLACIER seen the gold? the table by public training sets
if [ -s "$SET" ]; then
  "$kenv/bin/python" "$here/gl_pc_gate.py" split --dir "$G" --set "$SET" --judge gl || echo "split failed"
else
  echo "no class-3 set at $SET: no split by public training sets"
fi
echo "[$(date -Is)] gl_pc_gate done"
