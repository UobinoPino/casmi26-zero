#!/usr/bin/env bash
# The simulated library as the Kaggle dataset robertomanea/casmi26-glsim (cluster/gl_lib_pack.py), for the probe cell
# scripts/cells/gl_lib_probe.py. Every library folder named in PACK_TAGS that exists on this node is packed (the merge
# spectrum of each structure, sorted by mass), then the notebook's own search runs on the gold structures with the
# packed files; only if that gives what cluster/gl_sim_check.py measured is the dataset uploaded.
#   bash cluster/submit.sh --name glpack --host gpu01 --cpus 24 --mem 64 --hours 2 --no-stage -- bash cluster/gl_lib_pack.sh
#   PACK_TAGS="v1 v1b" the libraries (under /scratch_local/$USER/glsim) | PACK_UPLOAD=0: no upload
#   A library whose simulation job has not ended with "all chunks done" stops the job (PACK_FORCE=1: packed anyway).
# Files: /scratch_local/$USER/glsim-ds on this node (about 0.5 GB).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/dg16_env.sh"
source "$here/env.sh"
cd "$CASMI_REPO"
R="$CASMI_RESULTS/glsim"; L="/scratch_local/$USER/glsim"; D="/scratch_local/$USER/glsim-ds"
P="${CASMI_CPUS:-16}"; P="$((P > 4 ? P - 2 : 2))"
args=()
for t in ${PACK_TAGS:-v1 v1b}; do
  if ls "$L/$t"/chunk_*.npz > /dev/null 2>&1 && [ -s "$R/$t/structs.tsv" ]; then
    for f in "$R/$t"/logs/shard*.log; do          # a library still being simulated is not packed by halves
      [ -e "$f" ] || continue
      awk '/^==== job /{ok=0} /END \(all chunks done\)/{ok=1} END{exit !ok}' "$f" && continue      # one process: no pipe to break
      [ "${PACK_FORCE:-0}" = 1 ] && { echo "NOTE: $f does not end with 'all chunks done': packed anyway (PACK_FORCE=1)"; continue; }
      echo "library $t is not finished ($f: no 'END (all chunks done)' in its last run): wait for the simulation job, or PACK_FORCE=1"; exit 2
    done
    args+=(--lib "$L/$t" --structs "$R/$t/structs.tsv")
  else
    echo "NOTE: no library $t on $(hostname) ($L/$t, $R/$t/structs.tsv): packed without it"
  fi
done
[ ${#args[@]} -gt 0 ] || { echo "no library to pack on $(hostname): queue this job with --host gpu01"; exit 2; }
mkdir -p "$D"
echo "[$(date -Is)] gl_lib_pack on $(hostname) -> $D"
uv run python "$here/gl_lib_pack.py" pack "${args[@]}" --out "$D" --procs "$P" || { echo "PACK FAILED: nothing uploaded"; exit 1; }
uv run python "$here/gl_lib_pack.py" test --out "$D" --cell scripts/cells/gl_lib_probe.py \
  --train "/work/$USER/casmi-data/competition/train.parquet" --procs "$P" || { echo "PACK TEST FAILED: nothing uploaded"; exit 1; }
( cd "$D" && md5sum gl_lib_*.npy gl_lib_smiles.txt > gl_lib_md5.txt && cat gl_lib_md5.txt )
cat > "$D/dataset-metadata.json" <<META
{"title": "casmi26-glsim", "id": "robertomanea/casmi26-glsim", "licenses": [{"name": "other"}],
 "subtitle": "Simulated MS/MS spectra of natural-product structures, one merged spectrum each"}
META
ls -la "$D"; du -sh "$D"
if [ "${PACK_UPLOAD:-1}" = 1 ]; then
  if uv run --group dev kaggle datasets files robertomanea/casmi26-glsim > /dev/null 2>&1; then
    uv run --group dev kaggle datasets version -p "$D" -m "simulated library ($(date -I))" --dir-mode skip || { echo "UPLOAD FAILED"; exit 1; }
  else
    uv run --group dev kaggle datasets create -p "$D" --dir-mode skip || { echo "UPLOAD FAILED"; exit 1; }
  fi
  echo "uploaded: give Kaggle 10-20 minutes to process it, then on the laptop: bash scripts/ship_gll_probe.sh"
fi
echo "[$(date -Is)] gl_lib_pack done"
