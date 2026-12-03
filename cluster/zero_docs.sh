#!/usr/bin/env bash
# How documented PubChem's structures are (casmi26.zero.docs): the substance records deposited for every compound and
# the PubMed articles linked to it, from the two lists PubChem publishes in the folder our PubChem table came from
# (Compound/Extras: CID-SID.gz and CID-PMID.gz), counted per structure of our table and written sorted by mass:
#   docs.parquet   key14, mass, sids, pmids: the structures with more than one deposit or an article
# Each file's size, as the site declares it, is printed before the file is taken; the downloads stay on this node's
# scratch and are deleted once the table is written. The table goes to $CASMI_RESULTS/zero/docs, where every node reads
# it (to this node's /scratch_local/$USER/zero-docs when /work has no room: the log says which), and to Kaggle as the
# private dataset <account>/casmi26-zero-docs, which the kernel reads (scripts/ship_zero.sh --docs).
#   bash cluster/zero_docs.sh --submit      queued on the node that holds the PubChem table
# ZDOCS_UPLOAD=0: the table only. A table that is there is not built again (ZDOCS_AGAIN=1 builds it again).
# The lines to read: grep -hE "ZDOCS|FAILED" $CASMI_RESULTS/logs/zdocs.*.log
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=(); node=""
  line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
  case "$line" in ""|*"databases in /work/"*) ;; *) node="$(sed -E 's/.*zero_db on ([^ :]+): databases in.*/\1/' <<<"$line")" ;; esac
  if [ -z "$node" ] && [ ! -s "$DBW/pubchem_smiles.parquet" ]; then   # the table is on a node's scratch: the node of the bench reads it
    for name in zbench zrank; do
      line="$(grep -h "zero_${name#z} on " "$CASMI_RESULTS"/logs/"$name".*.log 2>/dev/null | tail -1)"
      [ -n "$line" ] && { node="$(sed -E "s/.*zero_${name#z} on ([^ :]+):.*/\1/" <<<"$line")"; break; }
    done
  fi
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the PubChem table is on $node: the job is queued there"; }
  for v in ZERO_DB ZERO_RAW ZERO_DOCS ZERO_PUBCHEM_URL ZDOCS_UPLOAD ZDOCS_AGAIN ZDOCS_CHECK; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zdocs --cpus 8 --mem 48 --hours 6 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_docs.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
RAW="${ZERO_RAW:-/scratch_local/$USER/zero-raw}"; mkdir -p "$RAW"
PC="${ZERO_PUBCHEM_URL:-https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras}"
slug="casmi26-zero-docs"
pc=""; for f in ${ZERO_DB:+"$ZERO_DB/pubchem_smiles.parquet"} "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$pc" ] || { echo "ZDOCS FAILED: no PubChem table visible from $(hostname) ($DBW, $DBS): queue the job on the node that holds it (bash cluster/zero_docs.sh --submit)"; exit 2; }
used="$(du -s --block-size=1G "/work/$USER" 2>/dev/null | cut -f1)"; limit="${CASMI_WORK_LIMIT_GB:-42}"
if [ -n "${ZERO_DOCS:-}" ]; then OUT="$ZERO_DOCS"
elif [ -s "$CASMI_RESULTS/zero/docs/docs.parquet" ] || [ "$(( ${used:-99} + 3 ))" -le "$limit" ]; then OUT="$CASMI_RESULTS/zero/docs"
else OUT="/scratch_local/$USER/zero-docs"; fi
mkdir -p "$OUT" || { echo "ZDOCS FAILED: $OUT cannot be written"; exit 2; }
echo "[$(date -Is)] zero_docs on $(hostname): PubChem table $pc, the table of the documentation in $OUT (/work/$USER uses ${used:-?} GB, limit $limit), downloads in $RAW ($(df -h "$RAW" | tail -1 | awk '{print $4}') free)"

mb() { awk -v b="${1:-0}" 'BEGIN { if (b + 0 > 0) printf "%.0f MB", b / 1048576; else printf "size not declared" }'; }
size_of() {   # what the site says the file weighs, in bytes (nothing when it does not say)
  curl -sSIL --connect-timeout 30 --max-time 60 "$1" 2>/dev/null | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { if (n + 0 > 0) print n }'
}
get() {   # url file: the declared size first, then a resumable download; the file appears only when it is complete
  local n free
  [ -s "$2" ] && { echo "ZDOCS have ${2##*/} ($(mb "$(wc -c < "$2")"))"; return 0; }
  n="$(size_of "$1")"
  free="$(df --output=avail -B1 "$RAW" 2>/dev/null | tail -1 | tr -dc 0-9)"
  echo "ZDOCS download ${1##*/}: $(mb "$n") declared by the site, $(mb "${free:-0}") free in $RAW"
  if [ -n "$n" ] && [ -n "$free" ] && [ "$(( n + 1073741824 ))" -gt "$free" ]; then
    echo "ZDOCS FAILED: $RAW has no room for ${1##*/}: give another folder with ZERO_RAW=..."; return 1
  fi
  curl -sSfL --connect-timeout 30 --retry 8 --retry-delay 15 -C - -o "$2.part" "$1" || { echo "ZDOCS FAILED: the site did not give ${1##*/}"; return 1; }
  mv "$2.part" "$2"; echo "[$(date -Is)] got ${2##*/} ($(mb "$(wc -c < "$2")"))"
}

if [ -s "$OUT/docs.parquet" ] && [ "${ZDOCS_AGAIN:-0}" != 1 ]; then
  echo "ZDOCS the table is there already: kept ($(mb "$(wc -c < "$OUT/docs.parquet")"); ZDOCS_AGAIN=1 builds it again)"
else
  zero_env || { echo "ZDOCS FAILED: the environment could not be built on $(hostname)"; exit 1; }
  get "$PC/CID-SID.gz" "$RAW/CID-SID.gz" || exit 1
  get "$PC/CID-PMID.gz" "$RAW/CID-PMID.gz" || exit 1
  rm -f "$OUT/docs.parquet.tmp"
  check="--check"; [ "${ZDOCS_CHECK:-1}" = 0 ] && check=""   # (0: a rehearsal on a table without caffeine)
  "$ZPY" -m casmi26.zero.docs build --sid "$RAW/CID-SID.gz" --pmid "$RAW/CID-PMID.gz" --pubchem "$pc" --out "$OUT/docs.parquet.tmp" $check \
    && mv "$OUT/docs.parquet.tmp" "$OUT/docs.parquet" || { rm -f "$OUT/docs.parquet.tmp"; echo "ZDOCS FAILED: the table was not built (the downloads stay in $RAW)"; exit 1; }
  rm -f "$RAW/CID-SID.gz" "$RAW/CID-PMID.gz"
fi
ls -lh "$OUT/docs.parquet"

if [ "${ZDOCS_UPLOAD:-1}" != 1 ]; then
  echo "ZDOCS table ready in $OUT, not uploaded (ZDOCS_UPLOAD=0)"
  echo "[$(date -Is)] zero_docs done"; exit 0
fi
# the account: the one the wheel's dataset names (the laptop's scripts/ship_zero.sh reads the same file), else this node's own
owner="${KAGGLE_USERNAME:-$("${ZPY:-python3}" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZDOCS FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the table waits in $OUT"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$OUT/docs.parquet" > "$OUT/upload.log" 2>&1
rc=$?; tail -3 "$OUT/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$OUT/upload.log" || { tail -15 "$OUT/upload.log"; echo "ZDOCS FAILED: the upload of $slug (whole output in $OUT/upload.log); the table waits in $OUT: launch again, nothing is downloaded twice"; exit 1; }
echo "ZDOCS uploaded: $slug (ready)"
echo "ZDOCS done: $OUT/docs.parquet"
echo "[$(date -Is)] zero_docs done"
