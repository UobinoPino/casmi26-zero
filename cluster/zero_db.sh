#!/usr/bin/env bash
# The structure universe of the new pipeline from the public sources, with our own builders (casmi26.databases): no
# pool, tier or index of another competitor.
#   coconut.parquet         COCONUT's CSV export: smiles, key14, formula, mass (known structures, bronze, decoys)
#   pubchem_smiles.parquet  PubChem's CID-InChI-Key + CID-SMILES: smiles, key14, mass, cid sorted by mass and read in
#                           windows (the PubChem lane, the decoys of the encoder and of the judge); about 6 GB
#   pubchem_bank.parquet    3% of it along the mass axis, in $CASMI_RESULTS/zero/bank: the encoder's PubChem decoys
# The raw downloads (about 9 GB) and the intermediate files stay on this node's scratch and are deleted once the parquet
# is written. The two files go to ZERO_DB: /work/$USER/casmi-data/zero-db when /work has room, else this node's
# /scratch_local/$USER/zero-db (the log says which: a file on a node's scratch is seen by that node only). A file
# that exists is not rebuilt. At the end: how much of the panel each source lists (needs the split of zero_prep.sh).
#   bash cluster/submit.sh --name zdb --cpus 8 --mem 48 --hours 8 --no-stage -- bash cluster/zero_db.sh
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
cd "$CASMI_REPO"
X="${X:-/work/$USER/casmi-data/external}"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"
RAW="${ZERO_RAW:-/scratch_local/$USER/zero-raw}"; mkdir -p "$RAW"
F="$CASMI_RESULTS/zero/folds"
PC="${ZERO_PUBCHEM_URL:-https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras}"
used="$(du -s --block-size=1G "/work/$USER" 2>/dev/null | cut -f1)"; limit="${CASMI_WORK_LIMIT_GB:-42}"
if [ -n "${ZERO_DB:-}" ]; then DB="$ZERO_DB"
elif [ -s "$DBW/pubchem_smiles.parquet" ]; then DB="$DBW"
elif [ -s "$DBS/pubchem_smiles.parquet" ]; then DB="$DBS"
elif [ -s "$RAW/pubchem_smiles.parquet" ] && [ ! -s "$RAW/CID-SMILES.gz" ]; then DB="$RAW"   # an earlier run that /work refused
elif [ "$(( ${used:-99} + 8 ))" -le "$limit" ]; then DB="$DBW"
else DB="$DBS"; fi
mkdir -p "$DB"
echo "[$(date -Is)] zero_db on $(hostname): databases in $DB (/work/$USER uses ${used:-?} GB, limit $limit), raw files in $RAW ($(df -h "$RAW" | tail -1 | awk '{print $4}') free)"

get() {   # url file: resumable download, the file appears only when it is complete
  [ -s "$2" ] && { echo "have $2 ($(du -h "$2" | cut -f1))"; return 0; }
  echo "[$(date -Is)] download $1"
  curl -sSfL --connect-timeout 30 --retry 8 --retry-delay 15 -C - -o "$2.part" "$1" || { echo "download failed: $1"; return 1; }
  mv "$2.part" "$2"; echo "[$(date -Is)] got $2 ($(du -h "$2" | cut -f1))"
}

# ---- COCONUT
if [ ! -s "$DB/coconut.parquet" ]; then
  co=""
  for f in "$X"/coconut*.csv "$X"/coconut*.csv.gz "$X"/coconut*/*.csv "$X"/coconut*.zip "$RAW"/coconut*.zip; do [ -e "$f" ] && { co="$f"; break; }; done
  if [ -z "$co" ]; then
    for m in 11 10 09; do
      u="${ZERO_COCONUT_URL:-https://coconut.s3.uni-jena.de/prod/downloads/2026-$m/coconut_csv-$m-2026.zip}"
      get "$u" "$RAW/coconut_csv-$m-2026.zip" && { co="$RAW/coconut_csv-$m-2026.zip"; break; }
    done
  fi
  [ -n "$co" ] || { echo "ZDB FAILED: no COCONUT export in $X and its site did not answer"; exit 1; }
  uv run casmi26-db coconut "$co" --out "$DB/coconut.parquet.tmp" && mv "$DB/coconut.parquet.tmp" "$DB/coconut.parquet" \
    || { echo "ZDB FAILED: COCONUT build"; exit 1; }
fi

# ---- PubChem: keys and masses from the InChI file, then the SMILES joined on the CID and sorted by mass
if [ ! -s "$DB/pubchem_smiles.parquet" ]; then
  free="$(df --output=avail -BG "$RAW" 2>/dev/null | tail -1 | tr -dc 0-9)"
  [ "${free:-0}" -ge "${ZERO_RAW_GB:-30}" ] || { echo "ZDB FAILED: $RAW has ${free:-?} GB free, the PubChem build needs about 30 (downloads, buckets, the sorted file): give another folder with ZERO_RAW=..."; exit 1; }
  if [ ! -s "$RAW/pubchem.parquet" ]; then
    get "$PC/CID-InChI-Key.gz" "$RAW/CID-InChI-Key.gz" || { echo "ZDB FAILED: PubChem's site did not give CID-InChI-Key.gz"; exit 1; }
    uv run casmi26-db pubchem "$RAW/CID-InChI-Key.gz" --out "$RAW/pubchem.parquet.tmp" && mv "$RAW/pubchem.parquet.tmp" "$RAW/pubchem.parquet" \
      || { echo "ZDB FAILED: PubChem keys"; exit 1; }
    rm -f "$RAW/CID-InChI-Key.gz"
  fi
  get "$PC/CID-SMILES.gz" "$RAW/CID-SMILES.gz" || { echo "ZDB FAILED: PubChem's site did not give CID-SMILES.gz"; exit 1; }
  uv run casmi26-db pubchem-smiles "$RAW/CID-SMILES.gz" --keys "$RAW/pubchem.parquet" --out "$RAW/pubchem_smiles.parquet" \
    || { echo "ZDB FAILED: PubChem SMILES join"; exit 1; }
  if [ "$DB" != "$RAW" ]; then
    cp "$RAW/pubchem_smiles.parquet" "$DB/pubchem_smiles.parquet.tmp" && mv "$DB/pubchem_smiles.parquet.tmp" "$DB/pubchem_smiles.parquet" \
      || { rm -f "$DB/pubchem_smiles.parquet.tmp"; echo "ZDB FAILED: no room for pubchem_smiles.parquet in $DB (it stays in $RAW: launch again with ZERO_DB=$DBS)"; exit 1; }
    rm -f "$RAW/pubchem_smiles.parquet"
  fi
  rm -f "$RAW/CID-SMILES.gz" "$RAW/pubchem.parquet"
fi

echo "== databases"
ls -lh "$DB"
uv run python - "$DB" <<'PY'
import sys
import pyarrow.parquet as pq
for name in ("coconut.parquet", "pubchem_smiles.parquet"):
    md = pq.ParquetFile(f"{sys.argv[1]}/{name}").metadata
    print(f"ZDB {name}: {md.num_rows:,} structures in {md.num_row_groups:,} row groups")
PY
# a sample of PubChem for the encoder's decoys: small, so it goes to /work, where every node reads it
B="$CASMI_RESULTS/zero/bank/pubchem_bank.parquet"
if [ ! -s "$B" ]; then
  uv run python -m casmi26.zero.encdata --pubchem "$DB/pubchem_smiles.parquet" --bank "$B" --bank-share "${ZERO_BANK_SHARE:-0.03}" || echo "ZBANK FAILED"
fi
if [ -s "$F/molecules.parquet" ]; then
  echo "== the panel in the sources"
  uv run python -m casmi26.zero.sources --folds "$F" --coconut "$DB/coconut.parquet" --pubchem "$DB/pubchem_smiles.parquet" || echo "ZSOURCES FAILED"
else
  echo "no split in $F yet: run cluster/zero_prep.sh, then this script again prints the panel's coverage (nothing is rebuilt)"
fi
echo "ZDB done: $DB"
echo "[$(date -Is)] zero_db done"
