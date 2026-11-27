#!/usr/bin/env bash
# Phase 0 of the new pipeline (src/casmi26/zero), CPU only: what the cluster holds, the two keys, split Z, duplicates.
#   1 sources  what /work and this node hold (COCONUT, PubChem, space left) and which public sites answer from here
#   2 folds    casmi26.zero.folds build: the panel (gold, silver, bronze), its margin, the ranker folds, the sealed part
#   3 check    no twin and no relative of the panel is trainable; 10,000 stored keys against the metric's function
#   4 dups     casmi26.zero.dups: spectra per molecule, molecules in several libraries, exact copies of spectra
# Results: $CASMI_RESULTS/zero/folds (molecules.parquet, panel.csv, manifest.json, dups.json, dup_rows.npy). The log ends
# with the lines to read (ZSUMMARY). A split that exists is never rebuilt (every model trained on it would lose its
# meaning): ZERO_REDO=1 forces it. ZERO_BRONZE=3000, ZERO_MARGIN=0.8.
#   bash cluster/submit.sh --name zprep --cpus 28 --mem 64 --hours 2 --no-stage -- bash cluster/zero_prep.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
Z="$CASMI_RESULTS/zero"; F="$Z/folds"; mkdir -p "$F"
X="${X:-/work/$USER/casmi-data/external}"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
[ -s "$comp/train.parquet" ] || { echo "no train.parquet in $comp"; exit 2; }
echo "[$(date -Is)] zero_prep on $(hostname): $P cores, results $F"

echo "== 1 sources"
used="$(du -s --block-size=1G "/work/$USER" 2>/dev/null | cut -f1)"
echo "space: /work/$USER uses ${used:-?} GB (quota about 50); /scratch_local has $(df -h /scratch_local 2>/dev/null | tail -1 | awk '{print $4}') free"
for d in "$X" "$HOME/casmi-db" "$DBW" "$DBS"; do
  [ -d "$d" ] || continue
  echo "-- $d"; ls -lhL "$d" 2>/dev/null | awk 'NR > 1 {print "   " $5 "\t" $9}' | head -30
done
probe() {   # name url: the status and the size the site answers with (headers only, nothing is downloaded)
  local h code size
  h="$(curl -sIL --max-time 25 "$2" 2>/dev/null | tr -d '\r')"
  code="$(printf '%s\n' "$h" | awk '/^HTTP/ {c = $2} END {print c}')"
  size="$(printf '%s\n' "$h" | awk 'tolower($1) == "content-length:" {s = $2} END {print s}')"
  [ "${size:-0}" -ge 1000000 ] 2>/dev/null && size="  ($((size / 1000000)) MB)" || size=""
  printf '   %-8s %-10s %s%s\n' "$1" "${code:-no answer}" "$2" "$size"
}
echo "-- public sites from this node"
probe coconut "${ZERO_COCONUT_URL:-https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv-11-2026.zip}"
probe pubchem "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"
probe pubchem "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz"
probe github "https://github.com/samgoldman97/ms-pred"
probe pypi "https://pypi.org/simple/torch/"

# COCONUT's key list (bronze = public natural products COCONUT lists): the file split K3 used, or our parquet, or the site
co=""
for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv "$X"/coconut*.zip "$DBW/coconut.parquet" "$DBS/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do
  [ -e "$f" ] && { co="$f"; break; }
done
if [ -z "$co" ]; then
  mkdir -p "$X"
  for m in 11 10 09; do
    u="https://coconut.s3.uni-jena.de/prod/downloads/2026-$m/coconut_csv-$m-2026.zip"; f="$X/coconut_csv-$m-2026.zip"
    if curl -sSfL --connect-timeout 30 --retry 3 --max-time 3600 -o "$f.part" "$u"; then mv "$f.part" "$f"; co="$f"; echo "downloaded $u"; break; fi
    rm -f "$f.part"
  done
fi
[ -n "$co" ] || { echo "no COCONUT file in $X and its site did not answer from this node: put COCONUT's CSV export there (coconut*.csv or .zip) and launch again"; exit 2; }
echo "COCONUT file: $co"

echo "== 2 folds"
if [ "${ZERO_REDO:-0}" = 1 ] || [ ! -s "$F/manifest.json" ]; then
  prev=""; [ -s "$CASMI_RESULTS/splits-k3/splitk_eval.csv" ] && prev="$CASMI_RESULTS/splits-k3"
  uv run python -m casmi26.zero.folds build --data "$comp" --coconut "$co" --out "$F" ${prev:+--prev "$prev"} \
    --bronze "${ZERO_BRONZE:-3000}" --margin "${ZERO_MARGIN:-0.8}" --procs "$P" || { echo "ZFOLDS FAILED"; exit 1; }
else
  echo "the split is already there ($F/manifest.json): kept (ZERO_REDO=1 rebuilds it)"
fi

echo "== 3 check"
uv run python -m casmi26.zero.folds check --out "$F" --sample 400 --procs "$P"; rc=$?

echo "== 4 dups"
if [ "${ZERO_REDO:-0}" = 1 ] || [ ! -s "$F/dups.json" ]; then
  uv run python -m casmi26.zero.dups --data "$comp" --folds "$F" > "$F/dups.log" 2>&1 || { tail -30 "$F/dups.log"; echo "ZDUPS FAILED"; }
  grep -E '^\[ *[0-9.]+s\]' "$F/dups.log" || true
fi

echo "== summary"
uv run python -m casmi26.zero.folds summary --out "$F"
[ "$rc" = 0 ] || { echo "ZCHECK FAILED: do not train on this split"; exit 1; }
echo "[$(date -Is)] zero_prep done"
