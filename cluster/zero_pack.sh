#!/usr/bin/env bash
# The pack for Kaggle: what src/casmi26/zero/infer.py needs next to the wheel, put together from the results of the
# bench, rehearsed on the visible test with this cluster's own PubChem table, then uploaded as private Kaggle datasets.
#   needs  the encoder (zero_enc.sh: enc_all.pt), the bench (zero_bench.sh: bench.json), Phase 1 (zero_rank.sh: the two
#          rankers and rank.json), the split, COCONUT and the PubChem table (zero_db.sh), the competition's test.parquet
#   gives  $CASMI_RESULTS/zero/pack: enc_all.pt, rank_K.txt, rank_P.txt, rank.json, table.json, bench.json,
#          molecules.parquet, coconut.parquet, the training spectra as the library reads them (meta.json, rows.parquet,
#          mols.parquet, known.parquet, bank_mass.npy, spec_off.npy, spec_mz.npy, spec_it.npy), pack.json and the
#          three lists of the rehearsal (rehearsal_main.csv, rehearsal_known.csv, rehearsal_library.csv), which the
#          kernel compares with its own on the same file;
#          $CASMI_RESULTS/zero/pack-check: the three lists of the rehearsal on the visible test (main, known, library)
#          on Kaggle  <account>/casmi26-zero (the pack) and <account>/casmi26-zero-db (pubchem_smiles.parquet: uploaded
#          when Kaggle does not have it yet, or again with ZPACK_DB=1)
# A rehearsal that fails stops the job before anything is uploaded. From the login node (every option after --submit
# goes to submit.sh; the job is queued on the node whose scratch holds the spectra and the PubChem table):
#   bash cluster/zero_pack.sh --submit [--after JOBID]
# ZPACK_UPLOAD=0 stops after the rehearsal. ZENC_RUN=name packs zero/enc-name, bench-name and rank-name into pack-name
# (dataset casmi26-zero-name). The log ends with the lines to read (ZINFER of the rehearsal, then ZPACK).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=(); node=""
  for name in zrank zbench; do   # the node of Phase 1 holds the spectra, the node of the bench the PubChem table: the same one
    line="$(grep -h "zero_${name#z} on " "$CASMI_RESULTS"/logs/"$name".*.log 2>/dev/null | tail -1)"
    [ -n "$line" ] && { node="$(sed -E "s/.*zero_${name#z} on ([^ :]+):.*/\1/" <<<"$line")"; break; }
  done
  if [ -z "$node" ]; then
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    case "$line" in ""|*"databases in /work/"*) ;; *) node="$(sed -E 's/.*zero_db on ([^ :]+): databases in.*/\1/' <<<"$line")" ;; esac
  fi
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the spectra and the PubChem table are on $node: the pack is queued there"; }
  for v in ZENC_RUN ZPACK_UPLOAD ZPACK_DB; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  exec bash "$here/submit.sh" --name zpack --cpus 28 --mem 48 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_pack.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; E="$CASMI_RESULTS/zero/enc${run:+-$run}"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"
R="$CASMI_RESULTS/zero/rank${run:+-$run}"; K="$CASMI_RESULTS/zero/pack${run:+-$run}"; T="$CASMI_RESULTS/zero/pack-check${run:+-$run}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
slug="casmi26-zero${run:+-$run}"
mkdir -p "$K" "$T" "$C"
echo "[$(date -Is)] zero_pack on $(hostname): $P cores, pack $K, spectra $C"
[ -s "$comp/test.parquet" ] || { echo "ZPACK FAILED: no test.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZPACK FAILED: no split in $F"; exit 2; }
[ -s "$E/enc_all.pt" ] || { echo "ZPACK FAILED: no enc_all.pt in $E: the encoder's all copy did not finish (grep -h ZENC $CASMI_RESULTS/logs/zenc.*.log)"; exit 2; }
[ -s "$B/bench.json" ] || { echo "ZPACK FAILED: no bench.json in $B: the bench did not finish"; exit 2; }
[ -s "$R/rank.json" ] && [ -s "$R/rank_K.txt" ] || { echo "ZPACK FAILED: no rankers in $R: Phase 1 did not finish (grep -hE 'ZRANK|FAILED' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
pc=""; for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$co" ] || { echo "ZPACK FAILED: no COCONUT table visible from $(hostname): the bench had one, the pack must hold the same"; exit 2; }
[ -n "$pc" ] || { echo "ZPACK FAILED: no PubChem table visible from $(hostname) ($DBW, $DBS): queue the job on the node of zero_db.sh (bash cluster/zero_pack.sh --submit)"; exit 2; }
zero_env || { echo "ZPACK FAILED: the environment could not be built on $(hostname)"; exit 1; }

echo "== 1 the training spectra"   # the cache of zero_rank.sh, kept when it is this split's; built here on another node
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZPACK FAILED: the spectra cache"; exit 1; }

echo "== 2 the pack"
files=(enc_all.pt rank_K.txt rank_P.txt rank.json table.json bench.json molecules.parquet coconut.parquet meta.json rows.parquet mols.parquet
       known.parquet bank_mass.npy spec_off.npy spec_mz.npy spec_it.npy pack.json rehearsal_main.csv rehearsal_known.csv rehearsal_library.csv)
for f in "${files[@]}"; do rm -f "$K/$f"; done   # an older pack's files, one by one: nothing else in the folder is touched
put() { cp "$1" "$K/$2.tmp" && mv "$K/$2.tmp" "$K/$2" || { echo "ZPACK FAILED: $1 did not fit in $K ($(df -h "$K" | tail -1 | awk '{print $4}') free)"; exit 1; }; }
put "$E/enc_all.pt" enc_all.pt
for f in rank_K.txt rank_P.txt rank.json table.json; do [ -s "$R/$f" ] && put "$R/$f" "$f"; done
put "$B/bench.json" bench.json
put "$F/molecules.parquet" molecules.parquet
put "$co" coconut.parquet
for f in meta.json rows.parquet mols.parquet known.parquet bank_mass.npy spec_off.npy spec_mz.npy spec_it.npy; do put "$C/$f" "$f"; done
"$ZPY" - "$K" "$pc" "$co" "$E" "$(git rev-parse --short HEAD 2>/dev/null)" <<'PY' || { echo "ZPACK FAILED: the pack's manifest"; exit 1; }
import hashlib
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

pack, pubchem, coconut, enc, commit = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


files = {p.name: {"bytes": p.stat().st_size, "md5": md5(p)} for p in sorted(pack.iterdir()) if p.is_file() and p.name != "pack.json"}
pm = pq.ParquetFile(pubchem).metadata
rank = json.loads((pack / "rank.json").read_text())
fold = json.loads((enc / "enc_fold.json").read_text()) if (enc / "enc_fold.json").exists() else {}
info = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "files": files,
        "pubchem": {"rows": pm.num_rows, "row_groups": pm.num_row_groups, "bytes": Path(pubchem).stat().st_size, "path": pubchem},
        "coconut": {"rows": pq.ParquetFile(coconut).metadata.num_rows, "path": coconut},
        "encoder": {"fold_best_step": fold.get("best_step"), "fold_steps": fold.get("steps"), "panel": (fold.get("panel") or {}).get("every", {}).get("both_all")},
        "kaggle": rank.get("kaggle"), "bench_board": {name: v.get("board") for name, v in (rank.get("variants") or {}).items()}}
(pack / "pack.json").write_text(json.dumps(info, indent=1) + "\n")
total = sum(f["bytes"] for f in files.values())
print(f"ZPACK pack of {info['made']} (commit {commit or 'unknown'}; the kernel's log names the pack it read the same way): "
      f"{len(files)} files, {total / 1e6:,.0f} MB; PubChem table {pm.num_rows:,} structures in {pm.num_row_groups:,} row groups "
      f"({info['pubchem']['bytes'] / 1e9:.1f} GB); COCONUT {info['coconut']['rows']:,}")
print("ZPACK lists the bench measured, on the board if the worlds' shares are right: "
      + "; ".join(f"{name}: gold {b['gold']:.3f}, every {b['every']:.3f}" for name, b in info["bench_board"].items() if b))
PY
ls -lh "$K"

echo "== 3 rehearsal on the visible test: the three lists, with the code and the files Kaggle will run"
for list in main known library; do
  echo "-- list $list"
  "$ZPY" -m casmi26.zero.infer --test "$comp/test.parquet" --pack "$K" --pubchem "$pc" --out "$T/$list/submission.csv" --list "$list" \
    --procs "$P" --errors raise || { echo "ZPACK FAILED: the rehearsal of the list $list (nothing was uploaded)"; exit 1; }
done
"$ZPY" - "$T" <<'PY' || echo "ZPACK warning: the three lists could not be compared"
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
subs = {name: pd.read_csv(root / name / "submission.csv").set_index("molecule_id")["smiles"] for name in ("main", "known", "library")}
first = {name: s.str.split(";").str[0] for name, s in subs.items()}
n = len(subs["main"])
print(f"ZPACK rehearsal: {n:,} molecules; the first structure is the same in main and known for {(first['main'] == first['known']).mean():.1%}, "
      f"in main and library for {(first['main'] == first['library']).mean():.1%}; molecules without a library list: "
      f"{(subs['library'] == 'C').mean():.1%}; without any list: {(subs['main'] == 'C').mean():.1%}")
PY
for list in main known library; do put "$T/$list/submission.csv" "rehearsal_$list.csv"; done   # the kernel compares its lists with these

if [ "${ZPACK_UPLOAD:-1}" != 1 ]; then
  echo "ZPACK pack ready in $K, not uploaded (ZPACK_UPLOAD=0)"
  echo "[$(date -Is)] zero_pack done"; exit 0
fi
echo "== 4 upload"
# the account: the one the wheel's dataset names (the laptop's scripts/ship_zero.sh reads the same file), else this node's own
owner="${KAGGLE_USERNAME:-$("$ZPY" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZPACK FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the pack waits in $K"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$K" > "$T/upload.log" 2>&1
rc=$?; tail -3 "$T/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$T/upload.log" || { tail -15 "$T/upload.log"; echo "ZPACK FAILED: the upload of $slug (whole output in $T/upload.log); the pack waits in $K"; exit 1; }
echo "ZPACK uploaded: $slug (ready)"
if [ "${ZPACK_DB:-0}" = 1 ] || ! uv run --group dev kaggle datasets status "$owner/casmi26-zero-db" >/dev/null 2>&1; then
  bash "$here/upload_models.sh" "$owner/casmi26-zero-db" "casmi26-zero-db" "$pc" > "$T/upload_db.log" 2>&1
  rc=$?; tail -3 "$T/upload_db.log" | grep -o "status: .*" | tail -1
  [ "$rc" = 0 ] && grep -q "ready" "$T/upload_db.log" || { tail -15 "$T/upload_db.log"; echo "ZPACK FAILED: the upload of casmi26-zero-db (whole output in $T/upload_db.log)"; exit 1; }
  echo "ZPACK uploaded: casmi26-zero-db (ready)"
else
  echo "ZPACK casmi26-zero-db is already on Kaggle: kept (ZPACK_DB=1 uploads the table again)"
fi
echo "ZPACK done: on the laptop, bash scripts/ship_zero.sh \"MESSAGE\""
echo "[$(date -Is)] zero_pack done"
