#!/usr/bin/env bash
# The documentation count by count (casmi26.zero.docs with --syn and --pat): next to the deposits and the articles of
# docs.parquet, the names PubChem lists for a compound and the patents that name it, from the same public folder
# (Compound/Extras: CID-SID.gz, CID-PMID.gz, CID-Synonym-filtered.gz, CID-Patent.gz), counted per structure of our
# PubChem table and written sorted by mass:
#   docs2.parquet   key14, mass, sids, pmids, syns, pats: the same structures as docs.parquet
# The learned promotion reads it (casmi26.zero.promo, cluster/zero_promo.sh); nothing else does, and docs.parquet is not
# touched. Each file's size, as the site declares it, is printed before the file is taken; the downloads stay on this
# node's scratch and are deleted once the table is written. The table goes next to docs.parquet ($CASMI_RESULTS/zero/docs,
# or this node's /scratch_local/$USER/zero-docs when /work has no room: the log says which).
#   bash cluster/zero_docs2.sh --submit      queued on the node that holds the PubChem table
# A file of names or of patents the site does not give, or that is not lines of CID, tab, a text, is left out and the
# table is built without its column (the log says ZDOCS2 WITHOUT). ZDOCS2_SKIP="pat" (or "syn", or "syn pat") leaves one
# out from the start. ZDOCS_UPLOAD=1 uploads the table to Kaggle as the private dataset <account>/casmi26-zero-docs2
# (not by default: the kernel reads it only once the promotion goes into a pack). A table that is there is not built
# again (ZDOCS_AGAIN=1 builds it again).
# When docs.parquet is there (next to the table, or ZDOCS2_BASE=FILE), its rows, deposits and articles are kept as they are
# and only the names and the patents are downloaded and counted (casmi26.zero.docs extend): CID-SID.gz and CID-PMID.gz
# are not asked of the site again. ZDOCS2_FULL=1 counts all four files anew.
# The lines to read: grep -hE "ZDOCS|FAILED" $(ls -t $CASMI_RESULTS/logs/zdocs2.*.log | head -1)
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
  for v in ZERO_DB ZERO_RAW ZERO_DOCS ZERO_PUBCHEM_URL ZDOCS_UPLOAD ZDOCS_AGAIN ZDOCS_CHECK ZDOCS2_SKIP ZDOCS2_BASE ZDOCS2_FULL; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zdocs2 --cpus 8 --mem 48 --hours 8 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_docs2.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
RAW="${ZERO_RAW:-/scratch_local/$USER/zero-raw}"; mkdir -p "$RAW"
PC="${ZERO_PUBCHEM_URL:-https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras}"
slug="casmi26-zero-docs2"
pc=""; for f in ${ZERO_DB:+"$ZERO_DB/pubchem_smiles.parquet"} "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$pc" ] || { echo "ZDOCS2 FAILED: no PubChem table visible from $(hostname) ($DBW, $DBS): queue the job on the node that holds it (bash cluster/zero_docs2.sh --submit)"; exit 2; }
used="$(du -s --block-size=1G "/work/$USER" 2>/dev/null | cut -f1)"; limit="${CASMI_WORK_LIMIT_GB:-42}"
if [ -n "${ZERO_DOCS:-}" ]; then OUT="$ZERO_DOCS"
elif [ -s "$CASMI_RESULTS/zero/docs/docs2.parquet" ] || [ "$(( ${used:-99} + 4 ))" -le "$limit" ]; then OUT="$CASMI_RESULTS/zero/docs"
else OUT="/scratch_local/$USER/zero-docs"; fi
mkdir -p "$OUT" || { echo "ZDOCS2 FAILED: $OUT cannot be written"; exit 2; }
echo "[$(date -Is)] zero_docs2 on $(hostname): PubChem table $pc, the table of the documentation in $OUT (/work/$USER uses ${used:-?} GB, limit $limit), downloads in $RAW ($(df -h "$RAW" | tail -1 | awk '{print $4}') free)"

mb() { awk -v b="${1:-0}" 'BEGIN { if (b + 0 > 0) printf "%.0f MB", b / 1048576; else printf "size not declared" }'; }
size_of() {   # what the site says the file weighs, in bytes (nothing when it does not say)
  curl -sSIL --connect-timeout 30 --max-time 60 "$1" 2>/dev/null | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { if (n + 0 > 0) print n }'
}
get() {   # url file: the declared size first, then a resumable download; the file appears only when it is complete
  local n free
  [ -s "$2" ] && { echo "ZDOCS2 have ${2##*/} ($(mb "$(wc -c < "$2")"))"; return 0; }
  n="$(size_of "$1")"
  free="$(df --output=avail -B1 "$RAW" 2>/dev/null | tail -1 | tr -dc 0-9)"
  echo "ZDOCS2 download ${1##*/}: $(mb "$n") declared by the site, $(mb "${free:-0}") free in $RAW"
  if [ -n "$n" ] && [ -n "$free" ] && [ "$(( n + 1073741824 ))" -gt "$free" ]; then
    echo "ZDOCS2 no room in $RAW for ${1##*/}: give another folder with ZERO_RAW=..."; return 1
  fi
  curl -sSfL --connect-timeout 30 --retry 8 --retry-delay 15 -C - -o "$2.part" "$1" || { echo "ZDOCS2 the site did not give ${1##*/}"; return 1; }
  mv "$2.part" "$2"; echo "[$(date -Is)] got ${2##*/} ($(mb "$(wc -c < "$2")"))"
}

if [ -s "$OUT/docs2.parquet" ] && [ "${ZDOCS_AGAIN:-0}" != 1 ]; then
  echo "ZDOCS2 the table is there already: kept ($(mb "$(wc -c < "$OUT/docs2.parquet")"); ZDOCS_AGAIN=1 builds it again)"
else
  zero_env || { echo "ZDOCS2 FAILED: the environment could not be built on $(hostname)"; exit 1; }
  base=""
  if [ "${ZDOCS2_FULL:-0}" != 1 ]; then                     # the table of the two counts, when it is there: its rows are kept
    for f in ${ZDOCS2_BASE:+"$ZDOCS2_BASE"} "$OUT/docs.parquet" "$CASMI_RESULTS/zero/docs/docs.parquet" "/scratch_local/$USER/zero-docs/docs.parquet"; do
      [ -s "$f" ] && { base="$f"; break; }
    done
    [ -z "${ZDOCS2_BASE:-}" ] || [ "$base" = "$ZDOCS2_BASE" ] || { echo "ZDOCS2 FAILED: ZDOCS2_BASE=$ZDOCS2_BASE is not there"; exit 2; }
  fi
  if [ -n "$base" ]; then
    echo "ZDOCS2 from $base: its rows, deposits and articles are kept; only the names and the patents are downloaded (ZDOCS2_FULL=1 counts all four files anew)"
  else
    get "$PC/CID-SID.gz" "$RAW/CID-SID.gz" || { echo "ZDOCS2 FAILED: CID-SID.gz"; exit 1; }
    get "$PC/CID-PMID.gz" "$RAW/CID-PMID.gz" || { echo "ZDOCS2 FAILED: CID-PMID.gz"; exit 1; }
  fi
  more=()
  for pair in "syn:CID-Synonym-filtered.gz" "pat:CID-Patent.gz"; do
    flag="${pair%%:*}"; name="${pair#*:}"
    case " ${ZDOCS2_SKIP:-} " in *" $flag "*) echo "ZDOCS2 WITHOUT $name: left out by ZDOCS2_SKIP"; continue ;; esac
    get "$PC/$name" "$RAW/$name" || { echo "ZDOCS2 WITHOUT $name: the table is built without its column"; continue; }
    # the file's first lines, as the site sent them: CID, tab, a text is what the code counts
    if "$ZPY" -c "
import sys
from casmi26.zero import docs
first = docs.head(sys.argv[1], 3)
print('ZDOCS2 ' + sys.argv[1].rsplit('/', 1)[-1] + ' starts with', first)
sys.exit(0 if first and all(len(x.split('\t')) >= 2 and x.split('\t')[0].strip().isdigit() for x in first) else 1)" "$RAW/$name"; then
      more+=("--$flag" "$RAW/$name")
    else
      echo "ZDOCS2 WITHOUT $name: it is not lines of CID, tab, a text; the table is built without its column"
    fi
  done
  rm -f "$OUT/docs2.parquet.tmp"
  check="--check"; [ "${ZDOCS_CHECK:-1}" = 0 ] && check=""   # (0: a rehearsal on a table without caffeine)
  if [ -n "$base" ]; then
    [ "${#more[@]}" -gt 0 ] || { echo "ZDOCS2 FAILED: neither the names nor the patents could be read: there is nothing to add to $base (the downloads stay in $RAW)"; exit 1; }
    how=(extend --base "$base")
  else
    how=(build --sid "$RAW/CID-SID.gz" --pmid "$RAW/CID-PMID.gz")
  fi
  "$ZPY" -m casmi26.zero.docs "${how[@]}" --pubchem "$pc" --out "$OUT/docs2.parquet.tmp" \
    ${more[@]+"${more[@]}"} $check \
    && mv "$OUT/docs2.parquet.tmp" "$OUT/docs2.parquet" || { rm -f "$OUT/docs2.parquet.tmp"; echo "ZDOCS2 FAILED: the table was not built (the downloads stay in $RAW; ZDOCS2_SKIP=pat or syn leaves a file out)"; exit 1; }
  rm -f "$RAW/CID-SID.gz" "$RAW/CID-PMID.gz" "$RAW/CID-Synonym-filtered.gz" "$RAW/CID-Patent.gz"
fi
ls -lh "$OUT/docs2.parquet"
"${ZPY:-python3}" -c "
import sys, pyarrow.parquet as pq
f = pq.ParquetFile(sys.argv[1])
print('ZDOCS2 columns:', ', '.join(f.schema_arrow.names), '|', f'{f.metadata.num_rows:,}', 'structures')" "$OUT/docs2.parquet" 2>/dev/null

if [ "${ZDOCS_UPLOAD:-0}" != 1 ]; then
  echo "ZDOCS2 done: $OUT/docs2.parquet (not uploaded: ZDOCS_UPLOAD=1 uploads it once the promotion goes into a pack)"
  echo "[$(date -Is)] zero_docs2 done"; exit 0
fi
owner="${KAGGLE_USERNAME:-$("${ZPY:-python3}" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZDOCS2 FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the table waits in $OUT"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$OUT/docs2.parquet" > "$OUT/upload2.log" 2>&1
rc=$?; tail -3 "$OUT/upload2.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$OUT/upload2.log" || { tail -15 "$OUT/upload2.log"; echo "ZDOCS2 FAILED: the upload of $slug (whole output in $OUT/upload2.log); the table waits in $OUT: launch again, nothing is downloaded twice"; exit 1; }
echo "ZDOCS2 uploaded: $slug (ready)"
echo "ZDOCS2 done: $OUT/docs2.parquet"
echo "[$(date -Is)] zero_docs2 done"
