#!/usr/bin/env bash
# The structure catalogs (ChEBI, LIPID MAPS, PubChemLite) among the kernel's known structures (casmi26.zero.catalogs): the
# bank of the public libraries (cluster/zero_extlib.sh) with the catalogs' structures added to ext_known.parquet, uploaded
# as a dataset of its own, casmi26-zero-extcat, which scripts/ship_zero.sh --extcat attaches in place of
# casmi26-zero-extlib. The bank of the libraries, and every kernel shipped with --ext, stay what they were.
#   needs  the libraries' bank ($CASMI_RESULTS/zero/extlib/bank), the split; the catalogs in
#          $CASMI_RESULTS/zero/catalogs/raw (SDF, CSV, TSV, plain, gzipped or zipped): the ones missing are downloaded
#          here (ZCAT_CHEBI, ZCAT_LIPIDMAPS, ZCAT_PUBCHEMLITE name other URLs); a file put there by hand is kept
#   gives  $CASMI_RESULTS/zero/extlib/bank-cat and, uploaded, the private dataset <account>/casmi26-zero-extcat
#   bash cluster/zero_catalogs.sh --submit      a CPU job (about half an hour)
# ZCAT_SKIP=pubchemlite leaves a catalog out (by name: chebi, lipidmaps, pubchemlite). ZCAT_UPLOAD=0: the bank only.
# The lines to read: grep -hE "ZCAT|FAILED" $(ls -t $CASMI_RESULTS/logs/zcat.*.log | head -1)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"

if [ "${1:-}" = "--submit" ]; then
  shift
  keep=()
  for v in ZCAT_SKIP ZCAT_UPLOAD ZCAT_CHEBI ZCAT_LIPIDMAPS ZCAT_PUBCHEMLITE; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  [ -s "$CASMI_RESULTS/zero/extlib/bank/ext_meta.json" ] || { echo "ZCAT FAILED: no bank of the libraries in $CASMI_RESULTS/zero/extlib/bank (bash cluster/zero_extlib.sh --submit)"; exit 2; }
  exec bash "$here/submit.sh" --name zcat --cpus 16 --mem 64 --hours 3 --no-stage "$@" -- env ${keep[@]+"${keep[@]}"} bash cluster/zero_catalogs.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
X="$CASMI_RESULTS/zero/extlib"; RAW="$CASMI_RESULTS/zero/catalogs/raw"; F="$CASMI_RESULTS/zero/folds"; OUT="$X/bank-cat"
slug="casmi26-zero-extcat"
echo "[$(date -Is)] zero_catalogs on $(hostname): the libraries' bank $X/bank, catalogs $RAW, the new bank $OUT"
[ -s "$X/bank/ext_meta.json" ] || { echo "ZCAT FAILED: no bank of the libraries in $X/bank"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZCAT FAILED: no split in $F"; exit 2; }
mkdir -p "$RAW"
have() { find "$RAW" -maxdepth 1 -type f -iname "*$1*" ! -name '*.part' | grep -q .; }
get() {   # get NAME FILE URL...: the first URL that answers, into RAW/FILE
  local name="$1" file="$2"; shift 2
  have "$name" && { echo "ZCAT $name: kept $(find "$RAW" -maxdepth 1 -type f -iname "*$name*" | head -1)"; return 0; }
  for u in "$@"; do
    [ -n "$u" ] || continue
    echo "[$(date -Is)] $name from $u"
    if curl -fsSL --retry 3 -m 3600 -o "$RAW/$file.part" "$u" && [ -s "$RAW/$file.part" ]; then
      mv "$RAW/$file.part" "$RAW/$file"; echo "ZCAT $name: $(du -h "$RAW/$file" | cut -f1) downloaded"; return 0
    fi
    rm -f "$RAW/$file.part"
  done
  echo "ZCAT $name: NOT downloaded (put the file in $RAW by hand, its name holding '$name')"; return 1
}
case ",${ZCAT_SKIP:-}," in *,chebi,*) ;; *)
  get chebi chebi_3star.sdf.gz "${ZCAT_CHEBI:-}" https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi_3_stars.sdf.gz \
    https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/ChEBI_complete_3star.sdf.gz https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi.sdf.gz ;; esac
case ",${ZCAT_SKIP:-}," in *,lipidmaps,*) ;; *)
  get lmsd LMSD.sdf.zip "${ZCAT_LIPIDMAPS:-}" "https://www.lipidmaps.org/files/?file=LMSD&ext=sdf.zip" ;; esac
case ",${ZCAT_SKIP:-}," in *,pubchemlite,*) ;; *)
  url="${ZCAT_PUBCHEMLITE:-}"
  if [ -z "$url" ] && ! have pubchemlite; then   # the latest version of the Zenodo record "PubChemLite for Exposomics"
    url="$(curl -fsSL -m 120 https://zenodo.org/api/records/4183801/versions/latest 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
f = [x for x in d.get("files", []) if "exposomics" in x["key"].lower() and x["key"].lower().endswith((".csv", ".csv.gz", ".zip"))]
f.sort(key=lambda x: x["key"])
print(f[-1]["links"]["self"] if f else "")' 2>/dev/null)"
    [ -n "$url" ] && echo "PubChemLite: $url"
  fi
  name="PubChemLite_exposomics.csv"; case "$url" in *.gz|*.gz/content) name="$name.gz" ;; *.zip|*.zip/content) name="PubChemLite_exposomics.zip" ;; esac
  get pubchemlite "$name" "$url" ;; esac
ls -lh "$RAW"
zero_env || { echo "ZCAT FAILED: the environment could not be built on $(hostname)"; exit 1; }
"$ZPY" -m casmi26.zero.catalogs --bank "$X/bank" --raw "$RAW" --folds "$F" --out "$OUT" ${ZCAT_SKIP:+--skip "$ZCAT_SKIP"} \
  || { echo "ZCAT FAILED: the bank with the catalogs"; exit 1; }
ls -lh "$OUT"; du -sh "$OUT"
if [ "${ZCAT_UPLOAD:-1}" != 1 ]; then
  echo "ZCAT bank ready in $OUT, not uploaded (ZCAT_UPLOAD=0)"; echo "[$(date -Is)] zero_catalogs done"; exit 0
fi
owner="${KAGGLE_USERNAME:-$("${ZPY:-python3}" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZCAT FAILED: no Kaggle account found: the bank waits in $OUT"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$OUT" > "$X/upload-cat.log" 2>&1
rc=$?; tail -3 "$X/upload-cat.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$X/upload-cat.log" || { tail -15 "$X/upload-cat.log" | sed -E "s#$owner#OWNER#g"; echo "ZCAT FAILED: the upload of $slug (whole output in $X/upload-cat.log); the bank waits in $OUT"; exit 1; }
echo "ZCAT uploaded: $slug (ready). On the laptop: bash scripts/ship_zero.sh ... --extcat ... (in place of --ext)"
echo "[$(date -Is)] zero_catalogs done"
